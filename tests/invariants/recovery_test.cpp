// Prefill Fabric - recovery and distributed regression tests.
// Copyright (c) 2026 Summon Software Labs. Apache-2.0.
//
// Requests that have to survive executors, workers, connections and processes
// that fail. Run without arguments to run all, or with the name of one test.
#include "tests/common/TestHarness.hpp"
#include "prefillfabric/scheduler.hpp"
#include "prefillfabric/chunking.hpp"
#include "prefillfabric/client.hpp"
#include "prefillfabric/coordinator.hpp"
#include "prefillfabric/worker.hpp"
#include "prefillfabric/exec/cpu_executor.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <thread>

using namespace prefillfabric;

namespace {

class ManualClock : public Clock {
 public:
  explicit ManualClock(Nanoseconds t = 0) : t_(t) {}
  Nanoseconds now() const noexcept override { return t_.load(); }
  void adv(Nanoseconds n) noexcept { t_.fetch_add(n); }
 private:
  std::atomic<Nanoseconds> t_;
};

void give_up(const char* why) {
  std::printf("[FAIL] %s\n", why);
  std::fflush(stdout);
  std::_Exit(1);
}
void pause_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

PrefillRequest mk(std::uint64_t id, std::uint64_t prompt, std::uint64_t tenant = 1) {
  PrefillRequest r;
  r.request_id = RequestId(id);
  r.tenant_id = TenantId(tenant);
  r.model.name = "m";
  r.model.revision = "1";
  r.prompt_token_count = prompt;
  r.compute_estimate = prompt;
  r.memory_estimate_bytes = prompt * 16;
  return r;
}
std::vector<std::uint32_t> toks(std::uint64_t n, std::uint32_t base = 100) {
  std::vector<std::uint32_t> v(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = base + static_cast<std::uint32_t>(i);
  return v;
}

struct FunctionExecutor : Executor {
  using Run = std::function<Result<ExecutorResult>(const ExecutionGroup&, const TokenResolver&)>;
  explicit FunctionExecutor(Run r) : run(std::move(r)) {}
  Run run;
  Result<ExecutorResult> execute(const ExecutionGroup& g, const TokenResolver& t) override { return run(g, t); }
  std::string name() const override { return "function"; }
  bool available() const override { return true; }
  DeviceDescriptor device() const override { return DeviceDescriptor(DeviceId(3), "unit-3", kBackendCpu, 0, 0, "", true); }
  std::string backend() const override { return kBackendCpu; }
};
Result<ExecutorResult> run_on_cpu(const ExecutionGroup& g, const TokenResolver& t) { CpuExecutor cpu; return cpu.execute(g, t); }

MemberResult done(const PrefillScheduler& sch, const DispatchedGroup& dg, std::size_t i) {
  const ExecutableMember& m = dg.group.members[i];
  MemberResult mr;
  mr.request_id = m.request_id;
  mr.attempt_id = m.attempt_id;
  mr.generation = m.generation;
  mr.tokens_completed = m.token_count;
  mr.epoch = sch.current_epoch();
  mr.worker = dg.assigned_worker;
  if (const auto w = sch.worker(dg.assigned_worker)) mr.boot = w->boot_id;
  return mr;
}

const char* const kState = "pf_recovery_test.pfstate";
struct StateFile { ~StateFile() { std::remove(kState); } };

// ---- wire helpers ----

bool send_msg(Socket& s, const Message& m) {
  auto b = encode_frame(m);
  return b.is_ok() && s.send_frame(b.value().data(), b.value().size()).is_ok();
}
bool readable(Socket& s, int ms) {
  fd_set rd;
  FD_ZERO(&rd);
  FD_SET(s.native(), &rd);
  timeval tv;
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  return ::select(0, &rd, nullptr, nullptr, &tv) > 0;
}
bool recv_msg(Socket& s, Message& out, int ms = 3000) {
  if (!readable(s, ms)) return false;
  auto f = s.recv_frame();
  if (!f) return false;
  auto m = decode_frame(f.value());
  if (!m) return false;
  out = m.value();
  return true;
}
Socket dial(std::uint16_t port) {
  auto c = Socket::connect("127.0.0.1", port);
  if (!c) give_up("no connection to the coordinator");
  return std::move(c.value());
}
Message registration(std::uint64_t id, std::uint64_t boot) {
  Message reg;
  reg.kind = MsgKind::worker_register;
  reg.worker.worker_id = WorkerId(id);
  reg.worker.boot_id = WorkerBootId(boot);
  reg.worker.backend = kBackendCpu;
  reg.worker.state = WorkerState::ready;
  return reg;
}
Message completion_of(const Message& dispatch, std::uint64_t id, WorkerBootId boot) {
  Message c;
  c.kind = MsgKind::completion;
  for (const auto& mem : dispatch.group.members) {
    MemberResult mr;
    mr.request_id = mem.request_id;
    mr.attempt_id = mem.attempt_id;
    mr.generation = mem.generation;
    mr.tokens_completed = mem.token_count;
    mr.epoch = dispatch.epoch;
    mr.worker = WorkerId(id);
    mr.boot = boot;
    c.member_results.push_back(mr);
  }
  return c;
}
bool wait_for(const std::function<bool()>& ready, int ms = 4000) {
  for (int i = 0; i < ms / 5; ++i) { if (ready()) return true; pause_ms(5); }
  return ready();
}

struct Service {
  Coordinator coord;
  explicit Service(SchedulerConfig cfg = SchedulerConfig()) : coord(cfg, std::make_shared<SteadyClock>(), 0) {
    if (!coord.start().is_ok()) give_up("the coordinator does not start");
  }
  bool reaches(std::uint64_t id, Lifecycle want) {
    return wait_for([&] { return coord.scheduler().lifecycle(RequestId(id)) == want; });
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Execution in the process
// ---------------------------------------------------------------------------

TEST(executor_that_fails_leaves_nothing_in_flight) {
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  int calls = 0;
  sch.attach_executor(std::make_shared<FunctionExecutor>([&](const ExecutionGroup& g, const TokenResolver& t) {
    ++calls;
    if (calls == 1) return Result<ExecutorResult>::ok(ExecutorResult{});   // no result for the member
    if (calls == 2) throw std::runtime_error("device lost");
    return run_on_cpu(g, t);
  }), kBackendCpu);
  CHECK(sch.submit(mk(1, 100)).is_ok());
  CHECK(sch.drive_until_quiescent().is_ok());
  CHECK_EQ(calls, 3);
  CHECK(sch.lifecycle(RequestId(1)) == Lifecycle::completed);
  CHECK_EQ(sch.memory_reserved(), 0u);
}

TEST(submitting_while_an_executor_reads) {
  SchedulerConfig cfg;
  cfg.max_tokens_per_chunk = 64;
  PrefillScheduler sch(cfg, std::make_shared<SteadyClock>());
  std::atomic<std::uint64_t> next{2};
  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> wrong{0};
  std::atomic<std::uint64_t> executed{0};
  sch.attach_executor(std::make_shared<FunctionExecutor>([&](const ExecutionGroup& g, const TokenResolver& t) {
    // Reads for as long as a real executor would, while requests come in.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    while (std::chrono::steady_clock::now() < until)
      for (const auto& m : g.members) {
        const auto p = t.resolve_tokens(m.request_id, m.attempt_id, m.generation, m.token_start, m.token_count);
        if (!p || p.value()[0] != 100 + m.token_start) ++wrong;
      }
    executed += g.members.size();
    return run_on_cpu(g, t);
  }), kBackendCpu);
  std::vector<std::thread> submitters;
  for (int k = 0; k < 3; ++k)
    submitters.emplace_back([&] {
      while (!stop) {
        if (next < executed + 4000) (void)sch.submit_with_tokens(mk(next++, 64), toks(64));
        else std::this_thread::yield();
      }
    });
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < end && next < 60000) (void)sch.drive_until_quiescent(5);
  stop = true;
  for (auto& s : submitters) s.join();
  CHECK(executed > 0);
  CHECK_EQ(wrong.load(), 0u);
}

TEST(ended_requests_are_forgotten_in_time) {
  SchedulerConfig cfg;
  PrefillScheduler sch(cfg, std::make_shared<ManualClock>());
  sch.attach_executor(std::make_shared<CpuExecutor>(), kBackendCpu);
  for (std::uint64_t i = 1; i <= 101000; ++i) {
    PrefillRequest r = mk(i, 2);
    r.reusable_prefix.token_count = 2;
    r.reusable_prefix.validated = true;
    if (!sch.submit_with_tokens(r, toks(2)).is_ok()) { CHECK(false); return; }
  }
  CHECK(sch.request_count() <= 100001);
  CHECK(sch.lifecycle(RequestId(101000)) == Lifecycle::completed);
}

TEST(queue_delay_counts_waiting_only) {
  SchedulerConfig cfg;
  cfg.max_tokens_per_chunk = 100;
  auto clock = std::make_shared<ManualClock>();
  PrefillScheduler sch(cfg, clock);
  PrefillRequest r = mk(1, 300);
  r.max_queue_delay = 1000;
  CHECK(sch.submit(r).is_ok());
  for (int chunk = 0; chunk < 3; ++chunk) {
    const auto b = sch.run_cycle();
    CHECK(b.is_ok() && b.value().groups.size() == 1);
    if (!b || b.value().groups.size() != 1) return;
    clock->adv(900);   // the chunk runs
    CHECK(sch.report_completion(done(sch, b.value().groups[0], 0)).is_ok());
  }
  CHECK(sch.lifecycle(RequestId(1)) == Lifecycle::completed);
}

TEST(cycle_budget_and_expiry_policy_hold) {
  SchedulerConfig cfg;
  cfg.max_prefill_budget_per_cycle = 250;
  cfg.max_tokens_per_chunk = 100;
  cfg.drop_expired = false;
  auto clock = std::make_shared<ManualClock>();
  PrefillScheduler sch(cfg, clock);
  for (std::uint64_t i = 1; i <= 5; ++i) {
    PrefillRequest r = mk(i, 100);
    if (i == 1) r.deadline = 10;
    CHECK(sch.submit(r).is_ok());
  }
  clock->adv(50);
  const auto b = sch.run_cycle();
  CHECK(b.is_ok());
  CHECK_EQ(b.value().cycle_scheduled_tokens, 200u);
  CHECK(sch.lifecycle(RequestId(1)) == Lifecycle::dispatched);
}

TEST(work_goes_to_the_device_it_names) {
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  sch.attach_executor(std::make_shared<FunctionExecutor>(run_on_cpu), kBackendCpu);   // device 3, "unit-3"
  PrefillRequest other = mk(1, 10), by_name = mk(2, 10), fits = mk(3, 10);
  other.device = DeviceId(4);
  by_name.device_match = "unit-4";
  fits.device = DeviceId(3);
  fits.device_match = "unit-3";
  CHECK(sch.submit(other).is_ok());
  CHECK(sch.submit(by_name).is_ok());
  CHECK(sch.submit(fits).is_ok());
  CHECK(sch.drive_until_quiescent().is_ok());
  CHECK(sch.lifecycle(RequestId(1)) == Lifecycle::queued);
  CHECK(sch.lifecycle(RequestId(2)) == Lifecycle::queued);
  CHECK(sch.lifecycle(RequestId(3)) == Lifecycle::completed);
}

TEST(a_group_stays_within_its_memory_limit) {
  SchedulerConfig cfg;
  cfg.max_memory_per_group = 3500;
  PrefillScheduler sch(cfg, std::make_shared<ManualClock>());
  for (std::uint64_t i = 1; i <= 3; ++i) CHECK(sch.submit(mk(i, 100)).is_ok());   // 1600 bytes each
  const auto b = sch.run_cycle();
  CHECK(b.is_ok() && b.value().groups.size() == 1);
  if (!b || b.value().groups.size() != 1) return;
  CHECK_EQ(b.value().groups[0].group.members.size(), 2u);
  CHECK_EQ(b.value().groups[0].reserved_bytes, 3200u);
}

// ---------------------------------------------------------------------------
// Recovery
// ---------------------------------------------------------------------------

TEST(recovered_work_runs_in_a_new_process) {
  StateFile cleanup;
  {
    PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
    CHECK(sch.submit_with_tokens(mk(1, 500), toks(500)).is_ok());
    CHECK(sch.persist(kState).is_ok());
  }
  PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
  next.attach_executor(std::make_shared<CpuExecutor>(), kBackendCpu);
  CHECK(next.recover(kState).is_ok());
  CHECK(next.drive_until_quiescent().is_ok());
  CHECK(next.lifecycle(RequestId(1)) == Lifecycle::completed);
}

TEST(recovered_workers_get_work_once_they_register) {
  StateFile cleanup;
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  WorkerDescriptor w;
  w.worker_id = WorkerId(5);
  w.boot_id = WorkerBootId(9);
  w.backend = kBackendAny;
  w.state = WorkerState::ready;
  CHECK(sch.register_worker(w).is_ok());
  CHECK(sch.unregister_worker(WorkerId(0)).is_ok());
  CHECK(sch.submit(mk(1, 100)).is_ok());
  CHECK(sch.persist(kState).is_ok());
  PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(next.unregister_worker(WorkerId(0)).is_ok());
  CHECK(next.recover(kState).is_ok());
  CHECK(next.run_cycle().value().groups.empty());
  CHECK(next.register_worker(w).is_ok());
  CHECK_EQ(next.run_cycle().value().groups.size(), 1u);
}

TEST(work_dispatched_after_the_snapshot_is_stale) {
  StateFile cleanup;
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(sch.submit(mk(1, 100)).is_ok());
  CHECK(sch.persist(kState).is_ok());
  const auto before = sch.run_cycle();   // and then the process ends
  CHECK_EQ(before.value().groups.size(), 1u);
  PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(next.recover(kState).is_ok());
  CHECK_EQ(next.run_cycle().value().groups.size(), 1u);
  CHECK(!next.report_completion(done(sch, before.value().groups[0], 0)).is_ok());
}

TEST(a_clock_that_starts_over_keeps_deadlines) {
  StateFile cleanup;
  {
    PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>(1000000));
    PrefillRequest r = mk(1, 100), q = mk(2, 100);
    r.deadline = 1000500;
    q.max_queue_delay = 500;
    CHECK(sch.submit(r).is_ok());
    CHECK(sch.submit(q).is_ok());
    CHECK(sch.unregister_worker(WorkerId(0)).is_ok());
    CHECK(sch.persist(kState).is_ok());
  }
  auto clock = std::make_shared<ManualClock>(100);   // the machine was started again
  PrefillScheduler next(SchedulerConfig(), clock);
  CHECK(next.unregister_worker(WorkerId(0)).is_ok());
  CHECK(next.recover(kState).is_ok());
  clock->adv(400);
  CHECK(next.run_cycle().is_ok());
  CHECK(next.lifecycle(RequestId(1)) == Lifecycle::queued);
  CHECK(next.lifecycle(RequestId(2)) == Lifecycle::queued);
  clock->adv(200);
  CHECK(next.run_cycle().is_ok());
  CHECK(next.lifecycle(RequestId(1)) == Lifecycle::expired);
  CHECK(next.lifecycle(RequestId(2)) == Lifecycle::expired);
}

TEST(a_failed_save_keeps_the_previous_state) {
  StateFile cleanup;
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(sch.submit(mk(1, 100)).is_ok());
  CHECK(sch.persist(kState).is_ok());
  CHECK(sch.submit(mk(2, 100000)).is_ok());
  // The new state cannot be written past the first bytes: a region of the file
  // is locked by a reader.
  HANDLE h = CreateFileA(kState, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  CHECK(h != INVALID_HANDLE_VALUE);
  CHECK(LockFile(h, 64, 0, 1u << 20, 0) != 0);
  const bool saved = sch.persist(kState).is_ok();
  CHECK(UnlockFile(h, 64, 0, 1u << 20, 0) != 0);
  CloseHandle(h);
  PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(next.recover(kState).is_ok());
  CHECK_EQ(next.request_count(), saved ? 2u : 1u);
}

TEST(a_requested_cancel_survives_a_restart) {
  StateFile cleanup;
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(sch.submit(mk(1, 100)).is_ok());
  CHECK_EQ(sch.run_cycle().value().groups.size(), 1u);
  CHECK(sch.cancel(RequestId(1)).applied);
  CHECK(sch.persist(kState).is_ok());
  PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(next.recover(kState).is_ok());
  CHECK(next.lifecycle(RequestId(1)) == Lifecycle::cancelled);
  CHECK(next.run_cycle().value().groups.empty());
}

TEST(a_restart_does_not_count_running_as_waiting) {
  StateFile cleanup;
  auto clock = std::make_shared<ManualClock>(1000);
  PrefillScheduler sch(SchedulerConfig(), clock);
  PrefillRequest r = mk(1, 100);
  r.max_queue_delay = 500;
  CHECK(sch.submit(r).is_ok());
  CHECK_EQ(sch.run_cycle().value().groups.size(), 1u);
  clock->adv(1000);
  CHECK(sch.roll_epoch().is_ok());   // the chunk ran until now and is queued again
  CHECK(sch.lifecycle(RequestId(1)) == Lifecycle::queued);
  CHECK(sch.persist(kState).is_ok());
  clock->adv(100);
  PrefillScheduler next(SchedulerConfig(), clock);
  CHECK(next.recover(kState).is_ok());
  CHECK(next.persist(kState).is_ok());
  PrefillScheduler after(SchedulerConfig(), clock);   // and once more
  CHECK(after.recover(kState).is_ok());
  CHECK_EQ(next.run_cycle().value().groups.size(), 1u);
  CHECK_EQ(after.run_cycle().value().groups.size(), 1u);
}

TEST(an_older_state_never_replaces_a_newer_one) {
  StateFile cleanup;
  PrefillScheduler sch(SchedulerConfig(), std::make_shared<ManualClock>());
  CHECK(sch.submit(mk(1, 10)).is_ok());
  CHECK(sch.persist(kState).is_ok());
  for (std::uint64_t id = 2; id <= 21; ++id) {
    // A reader keeps two saves from replacing the file and then lets them go.
    HANDLE h = CreateFileA(kState, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    bool first = false, second = false;
    std::thread a([&] { first = sch.persist(kState).is_ok(); });
    pause_ms(15 + static_cast<int>(id));
    CHECK(sch.submit(mk(id, 10)).is_ok());
    std::thread b([&] { second = sch.persist(kState).is_ok(); });
    pause_ms(40);
    CloseHandle(h);
    a.join();
    b.join();
    CHECK(first && second);
    PrefillScheduler next(SchedulerConfig(), std::make_shared<ManualClock>());
    CHECK(next.recover(kState).is_ok());
    CHECK_EQ(next.request_count(), static_cast<std::size_t>(id));
  }
}

// ---------------------------------------------------------------------------
// Coordinator, worker and client
// ---------------------------------------------------------------------------

TEST(a_worker_that_leaves_returns_its_work) {
  Service sv;
  Socket w = dial(sv.coord.port());
  Message m;
  CHECK(send_msg(w, registration(1, 100)) && recv_msg(w, m));
  Message bye;
  bye.kind = MsgKind::shutdown;
  CHECK(send_msg(w, bye) && recv_msg(w, m) && m.kind == MsgKind::shutdown_ack);
  pause_ms(50);
  CHECK_EQ(sv.coord.worker_count(), 0u);
  CHECK(sv.coord.scheduler().submit(mk(1, 100)).is_ok());
  pause_ms(50);
  CHECK(sv.coord.scheduler().lifecycle(RequestId(1)) == Lifecycle::queued);   // not lost in the old connection
}

TEST(the_acknowledgement_comes_before_the_work) {
  SchedulerConfig cfg;
  cfg.max_tokens_per_chunk = 1000000;
  cfg.max_tokens_per_group = 1000000;
  Service sv(cfg);
  for (std::uint64_t i = 1; i <= 40; ++i) {
    CHECK(sv.coord.scheduler().submit_with_tokens(mk(i, 20), toks(20)).is_ok());
    Socket w = dial(sv.coord.port());
    Message m;
    CHECK(send_msg(w, registration(i, 100)));
    CHECK(recv_msg(w, m) && m.kind == MsgKind::worker_register_ack);
    CHECK(recv_msg(w, m) && m.kind == MsgKind::dispatch);
    CHECK(send_msg(w, completion_of(m, i, WorkerBootId(100))));
    CHECK(sv.reaches(i, Lifecycle::completed));
  }
}

TEST(a_worker_without_a_boot_id_is_told_its_own) {
  Service sv;
  Socket w = dial(sv.coord.port());
  Message m;
  CHECK(send_msg(w, registration(1, 0)) && recv_msg(w, m));
  const WorkerBootId boot = m.worker.boot_id;
  CHECK(sv.coord.scheduler().submit(mk(1, 100)).is_ok());
  CHECK(recv_msg(w, m) && m.kind == MsgKind::dispatch);
  CHECK(send_msg(w, completion_of(m, 1, boot)));
  CHECK(sv.reaches(1, Lifecycle::completed));
}

TEST(a_request_that_cannot_be_sent_costs_no_worker) {
  SchedulerConfig cfg;
  cfg.max_tokens_per_chunk = cfg.max_tokens_per_group = 32u << 20;
  Service sv(cfg);
  Socket w = dial(sv.coord.port());
  Message m;
  CHECK(send_msg(w, registration(1, 100)) && recv_msg(w, m));
  CHECK(sv.coord.scheduler().submit(mk(1, 17u << 20)).is_ok());   // more than a frame holds
  CHECK(sv.reaches(1, Lifecycle::failed_non_retryable));
  CHECK_EQ(sv.coord.worker_count(), 1u);
  CHECK(sv.coord.scheduler().submit(mk(2, 100)).is_ok());
  CHECK(recv_msg(w, m) && m.kind == MsgKind::dispatch);
}

TEST(a_worker_that_does_not_read_holds_up_nothing) {
  SchedulerConfig cfg;
  cfg.max_tokens_per_chunk = cfg.max_tokens_per_group = 32u << 20;
  auto sv = std::make_unique<Service>(cfg);
  Socket w = dial(sv->coord.port());
  Message m;
  CHECK(send_msg(w, registration(1, 100)) && recv_msg(w, m));
  CHECK(sv->coord.scheduler().submit(mk(1, 15u << 20)).is_ok());
  CHECK(sv->reaches(1, Lifecycle::dispatched));
  pause_ms(200);
  std::atomic<bool> stopped{false};
  std::thread stopper([&] { sv->coord.shutdown(); stopped = true; });
  if (!wait_for([&] { return stopped.load(); })) give_up("shutdown waits for the worker");
  stopper.join();
}

TEST(every_client_message_is_answered) {
  Service sv;
  Socket c = dial(sv.coord.port());
  Message m;
  m.kind = MsgKind::hello;
  CHECK(send_msg(c, m));
  const std::vector<std::uint8_t> cut_short = {kProtocolVersion, static_cast<std::uint8_t>(MsgKind::submit), 1, 2, 3};
  CHECK(c.send_frame(cut_short.data(), cut_short.size()).is_ok());
  CHECK(recv_msg(c, m, 1000) && m.kind == MsgKind::error);
  m = Message();
  m.kind = MsgKind::pong;
  CHECK(send_msg(c, m));
  CHECK(recv_msg(c, m, 1000) && m.kind == MsgKind::error);
}

TEST(a_client_learns_whether_its_cancel_applied) {
  Service sv;
  CHECK(sv.coord.scheduler().submit(mk(1, 100)).is_ok());
  Client c("127.0.0.1", sv.coord.port());
  CHECK(c.connect().is_ok());
  const auto first = c.cancel(RequestId(1));
  CHECK(first.is_ok() && first.value().applied);
  const auto second = c.cancel(RequestId(1));
  CHECK(second.is_ok() && !second.value().applied && second.value().was_terminal);
  CHECK(second.value().code == ErrorCode::terminal_cancelled);
}

TEST(a_worker_state_out_of_range_is_refused) {
  Message reg = registration(1, 100);
  reg.worker.state = static_cast<WorkerState>(77);
  const auto body = encode_frame(reg);
  CHECK(body.is_ok() && !decode_frame(body.value()).is_ok());
}

TEST(a_worker_that_connects_again_gets_its_work_back) {
  Service sv;
  Socket w = dial(sv.coord.port());
  Message m;
  CHECK(send_msg(w, registration(1, 100)) && recv_msg(w, m));
  CHECK(sv.coord.scheduler().submit(mk(1, 100)).is_ok());
  CHECK(recv_msg(w, m) && m.kind == MsgKind::dispatch);
  // The same process, before the coordinator sees its first connection end.
  Socket again = dial(sv.coord.port());
  CHECK(send_msg(again, registration(1, 100)));
  CHECK(recv_msg(again, m) && m.kind == MsgKind::worker_register_ack);
  CHECK(recv_msg(again, m) && m.kind == MsgKind::dispatch);
  CHECK(send_msg(again, completion_of(m, 1, WorkerBootId(100))));
  CHECK(sv.reaches(1, Lifecycle::completed));
}

TEST(a_device_with_the_number_zero_gets_its_work) {
  Service sv;
  Message reg = registration(1, 100);
  reg.worker.devices.push_back(DeviceDescriptor(DeviceId(0), "gpu-a", kBackendCpu, 0, 0, "", true));
  Socket w = dial(sv.coord.port());
  Message m;
  CHECK(send_msg(w, reg) && recv_msg(w, m));
  PrefillRequest r = mk(1, 100);
  r.device_match = "gpu-a";
  CHECK(sv.coord.scheduler().submit(r).is_ok());
  CHECK(recv_msg(w, m) && m.kind == MsgKind::dispatch);
}

TEST(a_client_is_told_that_a_request_is_unknown) {
  Service sv;
  CHECK(sv.coord.scheduler().submit(mk(1, 100)).is_ok());
  Client c("127.0.0.1", sv.coord.port());
  CHECK(c.connect().is_ok());
  const auto known = c.query_explain(RequestId(1));
  CHECK(known.is_ok());
  CHECK(known.value().explain.request_id == RequestId(1));
  CHECK(known.value().explain.lifecycle == "queued");
  const auto unknown = c.query_explain(RequestId(2));
  CHECK(!unknown.is_ok() && unknown.error().code == ErrorCode::not_found);
}

TEST(truncated_statistics_are_refused) {
  Message m;
  m.kind = MsgKind::stats_resp;
  m.stats.completed = 7;
  auto body = encode_frame(m);
  CHECK(body.is_ok());
  const auto whole = decode_frame(body.value());
  CHECK(whole.is_ok() && whole.value().stats.completed == 7);
  body.value().resize(body.value().size() - 8);
  const auto cut = decode_frame(body.value());
  CHECK(!cut.is_ok() && cut.error().code == ErrorCode::truncation);
}

TEST(a_failure_code_survives_the_wire) {
  for (const auto code : {ErrorCode::ok, ErrorCode::out_of_range, ErrorCode::memory_unavailable,
                          ErrorCode::stale_generation, ErrorCode::executor_failure, ErrorCode::cuda_error,
                          ErrorCode::io_failure, ErrorCode::already_dispatching}) {
    Message m;
    m.kind = MsgKind::completion;
    m.member_results.emplace_back();
    m.member_results[0].failure_code = code;
    const auto body = encode_frame(m);
    CHECK(body.is_ok());
    const auto back = decode_frame(body.value());
    CHECK(back.is_ok() && back.value().member_results.size() == 1);
    if (back && back.value().member_results.size() == 1)
      CHECK(back.value().member_results[0].failure_code == code);
  }
}

TEST(a_dispatch_beyond_its_tokens_is_refused) {
  Listener coordinator;
  CHECK(coordinator.start().is_ok());
  std::atomic<int> resolved{-1};
  Worker w(WorkerId(1), "127.0.0.1", coordinator.port(), std::make_shared<FunctionExecutor>([&](const ExecutionGroup& g, const TokenResolver& tokens) {
    const ExecutableMember& x = g.members[0];
    resolved = tokens.resolve_tokens(x.request_id, x.attempt_id, x.generation, x.token_start, x.token_count).is_ok() ? 1 : 0;
    return Result<ExecutorResult>::ok(ExecutorResult{});
  }), kBackendCpu);
  std::thread t([&] { (void)w.run(); });
  auto accepted = coordinator.accept();
  if (!accepted) give_up("the worker does not connect");
  Socket s = std::move(accepted.value());
  Message m, ack, d;
  CHECK(recv_msg(s, m) && m.kind == MsgKind::worker_register);
  ack.kind = MsgKind::worker_register_ack;
  ack.epoch = Epoch(1);
  CHECK(send_msg(s, ack));
  ExecutableMember mem;
  mem.request_id = RequestId(1);
  mem.token_start = 1;
  mem.token_count = ~0ULL;   // start + count is 0
  d.kind = MsgKind::dispatch;
  d.group.members.push_back(mem);
  d.member_tokens = {1u, 2u};
  d.member_token_offsets = {0u, 2u};
  CHECK(send_msg(s, d));
  CHECK(recv_msg(s, m) && m.kind == MsgKind::completion);
  CHECK_EQ(resolved.load(), 0);
  w.request_shutdown();
  t.join();
}

TEST(a_port_has_one_coordinator) {
  Service sv;
  Coordinator second(SchedulerConfig(), std::make_shared<SteadyClock>(), sv.coord.port());
  CHECK(!second.start().is_ok());
}

TEST(a_waiting_worker_stops_when_told) {
  Service sv;
  Worker w(WorkerId(1), "127.0.0.1", sv.coord.port(), std::make_shared<CpuExecutor>(), kBackendCpu);
  std::atomic<int> result{0};
  std::thread t([&] { result = w.run().is_ok() ? 1 : 2; });
  CHECK(wait_for([&] { return sv.coord.worker_count() == 1; }));
  pause_ms(50);
  w.request_shutdown();
  if (!wait_for([&] { return result != 0; })) give_up("the worker keeps waiting for work");
  t.join();
  CHECK_EQ(result.load(), 1);
}

TEST(a_worker_survives_its_executor) {
  Service sv;
  std::atomic<int> calls{0};
  Worker w(WorkerId(1), "127.0.0.1", sv.coord.port(), std::make_shared<FunctionExecutor>([&](const ExecutionGroup& g, const TokenResolver& t) {
    if (++calls == 1) return Result<ExecutorResult>::ok(ExecutorResult{});
    return run_on_cpu(g, t);
  }), kBackendCpu);
  std::thread t([&] { (void)w.run(); });
  PrefillRequest r = mk(1, 100);
  CHECK(sv.coord.scheduler().submit(r).is_ok());
  if (!sv.reaches(1, Lifecycle::completed)) give_up("a member without a result stays in flight");
  sv.coord.shutdown();
  t.join();
}

TEST(the_command_line_reports_failures) {
#ifdef PFABRIC_EXE
  Service sv;
  CHECK(sv.coord.scheduler().submit(mk(7, 100)).is_ok());
  const auto cli = [&](const std::string& args) {
    const std::string cmd = "\"\"" + std::string(PFABRIC_EXE) + "\" " + args + " --coord 127.0.0.1:" +
                            std::to_string(sv.coord.port()) + " > pf_recovery_out.txt 2>&1\"";
    return std::system(cmd.c_str());
  };
  CHECK(cli("cancel --request 7") == 0);
  CHECK(cli("cancel --request 7") != 0);
  CHECK(cli("submit --prompt 10 --tenant 5x") != 0);
  CHECK(cli("submit --prompt 10 --tenant 5") == 0);
  std::remove("pf_recovery_out.txt");
#endif
}

TEST(a_worker_names_a_backend_it_has) {
#ifdef PFABRIC_EXE
  Service sv;
  const std::string cmd = "\"\"" + std::string(PFABRIC_EXE) + "\" worker --id 9 --backend cud --coord 127.0.0.1:" +
                          std::to_string(sv.coord.port()) + " > pf_recovery_out.txt 2>&1\"";
  std::atomic<bool> ended{false};
  int rc = 0;
  std::thread t([&] { rc = std::system(cmd.c_str()); ended = true; });
  (void)wait_for([&] { return ended.load() || sv.coord.worker_count() > 0; });
  CHECK_EQ(sv.coord.worker_count(), 0u);
  sv.coord.shutdown();   // ends a worker that did start
  t.join();
  CHECK(rc != 0);
  std::remove("pf_recovery_out.txt");
#endif
}

int main(int argc, char** argv) {
  if (!net_init().is_ok()) return 2;
  int rc = 0;
  if (argc < 2) {
    rc = ::pf_test::run_all();
  } else {
    rc = 2;
    for (const auto& e : ::pf_test::TestRegistry::entries()) {
      if (std::string(argv[1]) != e.name) continue;
      e.fn();
      rc = ::pf_test::fail_counter() == 0 ? 0 : 1;
      std::printf("%s %s\n", rc == 0 ? "[PASS]" : "[FAIL]", e.name);
    }
  }
  std::fflush(stdout);
  net_cleanup();
  return rc;
}
