// Prefill Fabric - coordinator implementation.
// Copyright (c) 2026 Summon Software Labs. Apache-2.0.
#include "prefillfabric/coordinator.hpp"
#include <algorithm>
#include <chrono>
#include <exception>
#include <system_error>
#include <thread>

namespace prefillfabric {

// One peer. Dispatches come from the scheduling thread and answers from the
// thread that serves the peer; send_mtx keeps their frames apart.
struct Coordinator::Connection {
  explicit Connection(Socket s) : sock(std::move(s)) {}
  Socket sock;
  std::mutex send_mtx;

  bool send_locked(const Message& m) {
    auto b = encode_frame(m);
    if (!b) return false;
    if (sock.send_frame(b.value().data(), b.value().size())) return true;
    sock.interrupt();   // a frame may be cut short: nothing after it can be read
    return false;
  }
  bool send(const Message& m) {
    std::lock_guard<std::mutex> lk(send_mtx);
    return send_locked(m);
  }
  void send_error(const ErrorInfo& error, RequestId request = RequestId()) {
    Message e;
    e.kind = MsgKind::error;
    e.error = error;
    e.request_id = request;
    send(e);
  }
};

Coordinator::Coordinator(SchedulerConfig cfg, std::shared_ptr<Clock> clock, std::uint16_t port)
    : cfg_(cfg), clock_(std::move(clock)), listener_(port),
      scheduler_(std::make_shared<PrefillScheduler>(cfg_, clock_)) {}

Coordinator::~Coordinator() { shutdown(); }

std::uint16_t Coordinator::port() const { return listener_.port(); }
std::size_t Coordinator::worker_count() const {
  std::lock_guard<std::mutex> lk(conn_mtx_);
  return worker_socks_.size();
}

Result<void> Coordinator::start() {
  scheduler_->unregister_worker(WorkerId(0));
  auto r = listener_.start();
  if (!r) return r;
  stop_.store(false);
  accept_thread_ = std::thread([this] { accept_loop(); });
  schedule_thread_ = std::thread([this] { schedule_loop(); });
  return Result<void>::ok();
}

void Coordinator::shutdown() {
  if (stop_.exchange(true)) return;
  listener_.close();
  if (accept_thread_.joinable()) accept_thread_.join();
  // No new connection is accepted any more. The scheduling thread may be
  // sending on an open one and the handlers wait on theirs, so the
  // connections end first. The last handler is waited for before the caller
  // may destroy this object.
  {
    std::lock_guard<std::mutex> lk(conn_mtx_);
    for (const auto& c : open_socks_) c->sock.interrupt();
  }
  if (schedule_thread_.joinable()) schedule_thread_.join();
  std::unique_lock<std::mutex> lk(conn_mtx_);
  handlers_cv_.wait(lk, [this] { return active_handlers_ == 0; });
}

void Coordinator::accept_loop() {
  while (!stop_.load()) {
    auto s = listener_.accept();
    if (!s) { if (stop_.load()) break; std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
    auto conn = std::make_shared<Connection>(std::move(s.value()));
    // A peer that stops reading must not hold up the scheduling thread.
    conn->sock.set_send_timeout(10000);
    {
      std::lock_guard<std::mutex> lk(conn_mtx_);
      open_socks_.push_back(conn);
      ++active_handlers_;
    }
    const auto ended = [this](const std::shared_ptr<Connection>& c) {
      std::lock_guard<std::mutex> lk(conn_mtx_);
      open_socks_.erase(std::remove(open_socks_.begin(), open_socks_.end(), c), open_socks_.end());
      --active_handlers_;
      handlers_cv_.notify_all();
    };
    try {
      std::thread([this, conn, ended] {
        try {
          handle_connection(conn);
        } catch (const std::exception&) {
          // Out of memory for what this peer sent. The others are served on.
        }
        conn->sock.interrupt();
        ended(conn);
      }).detach();
    } catch (const std::system_error&) {
      ended(conn);   // no thread to serve it
    }
  }
}

void Coordinator::handle_connection(const std::shared_ptr<Connection>& conn) {
  auto fb = conn->sock.recv_frame();
  if (!fb) return;
  auto first = decode_frame(fb.value());
  if (!first) { conn->send_error(first.error()); return; }
  if (first.value().kind == MsgKind::hello) { serve_client(conn); return; }
  if (first.value().kind == MsgKind::worker_register && !first.value().worker.worker_id.is_nil()) {
    const WorkerDescriptor wd = first.value().worker;
    try {
      serve_worker(wd, conn);
    } catch (const std::exception&) {
      drop_worker(wd.worker_id, conn);
      throw;
    }
    // However the connection ended, nothing more is dispatched to it.
    drop_worker(wd.worker_id, conn);
    return;
  }
  conn->send_error(ErrorInfo(ErrorCode::protocol_violation, "expected hello or worker_register"));
}

// Only the connection that currently stands for the worker reports it lost.
// One that a re-registration replaced is stale, and its end must not take the
// restarted worker down with it.
void Coordinator::drop_worker(WorkerId id, const std::shared_ptr<Connection>& conn) {
  conn->sock.interrupt();
  std::lock_guard<std::mutex> lk(conn_mtx_);
  auto it = worker_socks_.find(id);
  if (it == worker_socks_.end() || it->second != conn) return;
  worker_socks_.erase(it);
  scheduler_->worker_lost(id);
}

void Coordinator::serve_worker(WorkerDescriptor wd, const std::shared_ptr<Connection>& conn) {
  {
    // Work may be dispatched as soon as the worker is registered. The worker
    // expects the acknowledgement first, so dispatches wait until it is sent.
    std::lock_guard<std::mutex> sending(conn->send_mtx);
    {
      std::lock_guard<std::mutex> lk(conn_mtx_);
      // A worker that connects again has given up its previous connection, and
      // with it the work that was sent there.
      if (worker_socks_.find(wd.worker_id) != worker_socks_.end()) scheduler_->worker_lost(wd.worker_id);
      const auto r = scheduler_->register_worker(wd);
      if (!r) {
        Message e; e.kind = MsgKind::error; e.error = r.error();
        conn->send_locked(e);
        return;
      }
      worker_socks_[wd.worker_id] = conn;
    }
    // The scheduler hands out a boot id when the worker has none.
    if (const auto known = scheduler_->worker(wd.worker_id)) wd.boot_id = known->boot_id;
    Message ack; ack.kind = MsgKind::worker_register_ack;
    ack.epoch = scheduler_->current_epoch();
    ack.worker = wd;
    if (!conn->send_locked(ack)) return;
  }
  while (!stop_.load()) {
    auto rb = conn->sock.recv_frame();
    if (!rb) return;
    auto msg = decode_frame(rb.value());
    if (!msg) { conn->send_error(msg.error()); continue; }
    if (msg.value().kind == MsgKind::completion) {
      // Every member result is applied on its own: a refused one is
      // answered with an error and does not drop the results after it.
      for (const auto& mr : msg.value().member_results) {
        auto res = scheduler_->report_completion(mr);
        if (!res) conn->send_error(res.error(), mr.request_id);
      }
    } else if (msg.value().kind == MsgKind::ping) {
      Message p; p.kind = MsgKind::pong;
      conn->send(p);
    } else if (msg.value().kind == MsgKind::shutdown) {
      Message a; a.kind = MsgKind::shutdown_ack;
      conn->send(a);
      return;
    }
  }
}

void Coordinator::serve_client(const std::shared_ptr<Connection>& conn) {
  while (!stop_.load()) {
    auto rb = conn->sock.recv_frame();
    if (!rb) return;
    auto msg = decode_frame(rb.value());
    if (!msg) { conn->send_error(msg.error()); continue; }   // the client waits for an answer
    const Message& m = msg.value();
    switch (m.kind) {
      case MsgKind::submit: {
        const auto res = scheduler_->submit_with_tokens(m.request, m.tokens);
        Message a; a.kind = MsgKind::submit_ack; a.request_id = m.request.request_id;
        if (res) a.accepted = true; else a.error = res.error();
        conn->send(a);
        break;
      }
      case MsgKind::cancel: {
        auto cr = scheduler_->cancel(m.request_id);
        Message a; a.kind = MsgKind::cancel_ack; a.request_id = m.request_id;
        a.applied = cr.applied; a.cancel_result = cr; a.error = ErrorInfo(cr.code, cr.message);
        conn->send(a);
        break;
      }
      case MsgKind::query_state: {
        Message a; a.kind = MsgKind::state; a.epoch = scheduler_->current_epoch();
        for (const auto& w : scheduler_->workers()) if (!w.worker_id.is_nil()) a.workers.push_back(w);
        conn->send(a);
        break;
      }
      case MsgKind::query_explain: {
        auto ex = scheduler_->explain(m.request_id);
        if (!ex) { conn->send_error(ex.error(), m.request_id); break; }
        Message a; a.kind = MsgKind::explain_resp; a.request_id = m.request_id;
        a.explain = ex.value(); a.attempt_id = ex.value().attempt_id; a.lifecycle = scheduler_->lifecycle(m.request_id).value_or(Lifecycle::submitted); a.generation = scheduler_->current_generation(m.request_id);
        conn->send(a);
        break;
      }
      case MsgKind::completion: {
        for (const auto& mr : m.member_results) {
          auto res = scheduler_->report_completion(mr);
          if (!res) conn->send_error(res.error(), mr.request_id);
        }
        break;
      }
      case MsgKind::roll_epoch: {
        auto rr = scheduler_->roll_epoch();
        if (rr) { Message a; a.kind = MsgKind::state; a.epoch = scheduler_->current_epoch(); conn->send(a); }
        break;
      }
      case MsgKind::query_stats: {
        Message a; a.kind = MsgKind::stats_resp; a.stats = scheduler_->stats();
        conn->send(a);
        break;
      }
      case MsgKind::shutdown: {
        Message a; a.kind = MsgKind::shutdown_ack;
        conn->send(a);
        return;
      }
      case MsgKind::ping: {
        Message a; a.kind = MsgKind::pong;
        conn->send(a);
        break;
      }
      default:
        conn->send_error(ErrorInfo(ErrorCode::protocol_violation, "unexpected message kind"));
        break;
    }
  }
}

void Coordinator::dispatch_group(const DispatchedGroup& dg) {
  std::shared_ptr<Connection> conn;
  {
    std::lock_guard<std::mutex> lk(conn_mtx_);
    auto it = worker_socks_.find(dg.assigned_worker);
    if (it == worker_socks_.end()) {
      scheduler_->worker_lost(dg.assigned_worker);
      return;
    }
    conn = it->second;
  }
  const auto worker = scheduler_->worker(dg.assigned_worker);
  Message d;
  d.kind = MsgKind::dispatch;
  d.group = dg.group;
  d.group.members.clear();
  d.epoch = scheduler_->current_epoch();
  if (worker) d.worker.boot_id = worker->boot_id;
  // A member that cannot be sent is the fault of its request. It fails alone;
  // the worker is healthy and stays in service.
  const auto fail = [&](const ExecutableMember& m, const char* why) {
    MemberResult mr;
    mr.request_id = m.request_id;
    mr.attempt_id = m.attempt_id;
    mr.generation = m.generation;
    mr.outcome = MemberOutcome::non_retryable_failure;
    mr.failure_code = ErrorCode::unsupported;
    mr.message = why;
    mr.epoch = d.epoch;
    mr.worker = dg.assigned_worker;
    mr.boot = d.worker.boot_id;
    (void)scheduler_->report_completion(mr);
  };
  d.member_token_offsets.push_back(0);
  for (const auto& m : dg.group.members) {
    const auto tokens = scheduler_->token_payload(m.request_id);
    if (!tokens || tokens->size() < m.token_start + m.token_count) {
      fail(m, "no token payload for the request");
      continue;
    }
    const auto from = tokens->begin() + static_cast<std::ptrdiff_t>(m.token_start);
    d.member_tokens.insert(d.member_tokens.end(), from, from + static_cast<std::ptrdiff_t>(m.token_count));
    d.member_token_offsets.push_back(d.member_tokens.size());
    d.group.members.push_back(m);
  }
  if (d.group.members.empty()) return;
  const auto frame = encode_frame(d);
  if (!frame || frame.value().size() > kFrameMaxBytes) {
    for (const auto& m : d.group.members) fail(m, "the dispatch exceeds the frame limit");
    return;
  }
  bool sent = false;
  {
    std::lock_guard<std::mutex> lk(conn->send_mtx);
    sent = conn->sock.send_frame(frame.value().data(), frame.value().size()).is_ok();
  }
  if (!sent) drop_worker(dg.assigned_worker, conn);
}

void Coordinator::schedule_loop() {
  while (!stop_.load()) {
    auto batch = scheduler_->run_cycle();
    if (batch) {
      for (const auto& dg : batch.value().groups) dispatch_group(dg);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

}  // namespace prefillfabric
