// Prefill Fabric - coordinator (distributed control plane).
// Copyright (c) 2026 Summon Software Labs. Apache-2.0.
#pragma once
#include <cstdint>
#include <string>
#include <memory>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <vector>
#include "prefillfabric/scheduler.hpp"
#include "prefillfabric/network.hpp"
#include "prefillfabric/protocol.hpp"

namespace prefillfabric {

// Coordinates distributed prefill across real worker OS processes over a
// framed TCP control plane. One listener accepts both workers and clients.
class Coordinator {
 public:
  Coordinator(SchedulerConfig cfg, std::shared_ptr<Clock> clock, std::uint16_t port);
  ~Coordinator();
  Coordinator(const Coordinator&) = delete;
  Coordinator& operator=(const Coordinator&) = delete;

  Result<void> start();
  void shutdown();
  std::uint16_t port() const;
  PrefillScheduler& scheduler() { return *scheduler_; }

  // Number of currently registered ready workers.
  std::size_t worker_count() const;

 private:
  struct Connection;

  void accept_loop();
  void handle_connection(const std::shared_ptr<Connection>& conn);
  void serve_worker(WorkerDescriptor wd, const std::shared_ptr<Connection>& conn);
  void serve_client(const std::shared_ptr<Connection>& conn);
  void drop_worker(WorkerId id, const std::shared_ptr<Connection>& conn);
  void schedule_loop();
  void dispatch_group(const DispatchedGroup& dg);

  SchedulerConfig cfg_;
  std::shared_ptr<Clock> clock_;
  Listener listener_;
  std::shared_ptr<PrefillScheduler> scheduler_;
  std::atomic<bool> stop_{false};
  std::thread accept_thread_;
  std::thread schedule_thread_;
  mutable std::mutex conn_mtx_;
  std::map<WorkerId, std::shared_ptr<Connection>, std::less<WorkerId>> worker_socks_;
  // Connection handlers run detached and use this object. shutdown() unblocks
  // them and waits for the last one, so none outlives the coordinator.
  std::vector<std::shared_ptr<Connection>> open_socks_;
  std::size_t active_handlers_ = 0;
  std::condition_variable handlers_cv_;
};

}  // namespace prefillfabric
