/*
  Copyright 2010-202x held jointly by participating institutions.
  Amanzi is released under the three-clause BSD License.
  The terms of use and "as is" disclaimer for this license are
  provided in the top-level COPYRIGHT file.

  Authors: Markus Berndt
           Ethan Coon (ecoon@lanl.gov)
*/

/*
  This is the state component of the Amanzi code.

  Collection of Observations on an unstructured mesh.
*/

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>

#include "UnstructuredObservations.hh"

#include "dbc.hh"
#include "errors.hh"
#include "exceptions.hh"
#include "State.hh"

namespace Amanzi {

namespace {
using Clock = std::chrono::steady_clock;

struct BatchedObservable {
  Teuchos::RCP<Observable> obs;
  int start_loc;
  std::size_t offset;
};

double
ElapsedSeconds(const Clock::time_point& start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

bool
EnvFlagEnabled(const char* name)
{
  const char* env = std::getenv(name);
  if (env == nullptr) return false;

  std::string value(env);
  return !(value.empty() || value == "0" || value == "false" || value == "FALSE" ||
           value == "off" || value == "OFF");
}

std::size_t
EnvUnsigned(const char* name, std::size_t default_value)
{
  const char* env = std::getenv(name);
  if (env == nullptr) return default_value;

  char* end = nullptr;
  unsigned long value = std::strtoul(env, &end, 10);
  if (end == env) return default_value;
  return static_cast<std::size_t>(value);
}

double
EnvDouble(const char* name, double default_value)
{
  const char* env = std::getenv(name);
  if (env == nullptr) return default_value;

  char* end = nullptr;
  double value = std::strtod(env, &end);
  if (end == env) return default_value;
  return value;
}
} // namespace

UnstructuredObservations::UnstructuredObservations(Teuchos::ParameterList& plist)
  : IOEvent(plist),
    write_(false),
    num_total_(0),
    count_(0),
    time_integrated_(false),
    observed_once_(false),
    timing_enabled_(EnvFlagEnabled("ATS_OBS_TIMING")),
    timing_mpi_enabled_(EnvFlagEnabled("ATS_OBS_TIMING_MPI")),
    timing_detail_enabled_(EnvFlagEnabled("ATS_OBS_TIMING_DETAIL")),
    timing_detail_interval_(EnvUnsigned("ATS_OBS_TIMING_DETAIL_INTERVAL", 5000)),
    timing_detail_slow_seconds_(EnvDouble("ATS_OBS_TIMING_SLOW_OBS_SECONDS", 1.0)),
    timing_detail_progress_seconds_(EnvDouble("ATS_OBS_TIMING_PROGRESS_SECONDS", 15.0)),
    timing_call_count_(0)
{
  // file information
  filename_ = plist.get<std::string>("observation output filename");
  delimiter_ = plist.get<std::string>("delimiter", ",");
  interval_ = plist.get<int>("write interval", 1);
  time_unit_ = plist.get<std::string>("time units", "s");
  Utils::Units unit;
  bool flag = false;
  time_unit_factor_ = unit.ConvertTime(1., "s", time_unit_, flag);

  // this sets the communicator
  writing_domain_ = plist.get<std::string>("domain", "domain");

  // interpret parameter list
  // loop over the sublists and create an observable for each
  if (plist.isSublist("observed quantities")) {
    Teuchos::ParameterList& oq_list = plist.sublist("observed quantities");
    for (auto it : oq_list) {
      if (oq_list.isSublist(it.first)) {
        auto obs = Teuchos::rcp(new Observable(oq_list.sublist(it.first)));
        observables_.emplace_back(obs);
        time_integrated_ |= obs->is_time_integrated();
      } else {
        Errors::Message msg;
        msg << "Observation list \"observed quantities\" should contain only sublists.";
        Exceptions::amanzi_throw(msg);
      }
    }

    if (observables_.size() == 0) {
      Errors::Message msg;
      msg << "Observation list \"observed quantities\" is empty.";
      Exceptions::amanzi_throw(msg);
    }

  } else {
    // old style, single list/single entry
    auto obs = Teuchos::rcp(new Observable(plist));
    observables_.emplace_back(obs);
    time_integrated_ |= obs->is_time_integrated();
  }
}

void
UnstructuredObservations::Setup(const Teuchos::Ptr<State>& S)
{
  // set the communicator
  comm_ = Teuchos::null;
  if (S->HasMesh(writing_domain_) ) comm_ = S->GetMesh(writing_domain_)->getComm();

  // require fields, evaluators
  for (auto& obs : observables_) {
    obs->set_comm(comm_);
    obs->Setup(S);
  }

  // what rank writes the file?
  write_ = false;
  if (comm_ != Teuchos::null && comm_->MyPID() == 0) write_ = true;
}

void
UnstructuredObservations::MakeObservations(const Teuchos::Ptr<State>& S)
{
  if (comm_ == Teuchos::null) return;

  auto make_start = Clock::now();

  if (!observed_once_) {
    // final setup, open file handle, etc
    auto phase_start = Clock::now();
    for (auto& obs : observables_) obs->FinalizeStructure(S);
    PrintTiming_("finalize structure", ElapsedSeconds(phase_start), observables_.size());

    phase_start = Clock::now();
    num_total_ = 0;
    for (const auto& obs : observables_) {
      int num_local = obs->get_num_vectors();
      int num_global = -1;
      comm_->MaxAll(&num_local, &num_global, 1);
      num_total_ += num_global;
      if (num_global <= 0) {
        // at last we can finally catch a bad observation name here -- no one
        // has this variable, it does not exist!
        Errors::Message msg;
        msg << "Invalid observation requested for variable \"" << obs->get_variable()
            << "\"; no such field exists.";
        Exceptions::amanzi_throw(msg);
      }
    }
    integrated_observation_.resize(num_total_);
    observed_once_ = true;
    PrintTiming_("count columns", ElapsedSeconds(phase_start), num_total_);

    phase_start = Clock::now();
    if (write_) InitFile_(S);
    PrintTiming_("init csv file", ElapsedSeconds(phase_start), num_total_);
  }

  bool dump_requested = DumpRequested(S->get_cycle(), S->get_time());
  if (time_integrated_) {
    if (dump_requested) {
      std::vector<double> observation(num_total_, Observable::nan);
      auto phase_start = Clock::now();
      UpdateObservations_(S, observation, false);
      PrintTiming_("update observations dump", ElapsedSeconds(phase_start), num_total_);

      phase_start = Clock::now();
      int loc_start = 0;
      for (auto& obs : observables_) {
        if (obs->is_time_integrated()) {
          for (int i = 0; i != obs->get_num_vectors(); ++i) {
            observation[loc_start + i] += integrated_observation_[loc_start + i];
            integrated_observation_[loc_start + i] = 0.;
          }
        }
        loc_start += obs->get_num_vectors();
      }
      PrintTiming_("merge integrated observations", ElapsedSeconds(phase_start), num_total_);

      // write
      phase_start = Clock::now();
      if (write_) Write_(S->get_time() * time_unit_factor_, observation);
      PrintTiming_("write csv row", ElapsedSeconds(phase_start), num_total_);
    } else {
      std::vector<double> observation(num_total_, Observable::nan);
      auto phase_start = Clock::now();
      UpdateObservations_(S, observation, true);
      PrintTiming_("update observations integrated", ElapsedSeconds(phase_start), num_total_);

      // loop over all observables
      phase_start = Clock::now();
      int loc_start = 0;
      for (auto& obs : observables_) {
        if (obs->is_time_integrated()) {
          for (int i = 0; i != obs->get_num_vectors(); ++i) {
            integrated_observation_[loc_start + i] += observation[loc_start + i];
          }
        }
        loc_start += obs->get_num_vectors();
      }
      PrintTiming_("accumulate integrated observations", ElapsedSeconds(phase_start), num_total_);
    }
  } else if (dump_requested) {
    std::vector<double> observation(num_total_, Observable::nan);
    auto phase_start = Clock::now();
    UpdateObservations_(S, observation, false);
    PrintTiming_("update observations dump", ElapsedSeconds(phase_start), num_total_);

    // write
    phase_start = Clock::now();
    if (write_) Write_(S->get_time() * time_unit_factor_, observation);
    PrintTiming_("write csv row", ElapsedSeconds(phase_start), num_total_);
  }

  PrintTiming_("make observations total", ElapsedSeconds(make_start), num_total_);
}

void
UnstructuredObservations::UpdateObservations_(const Teuchos::Ptr<State>& S,
                                              std::vector<double>& observation,
                                              bool time_integrated_only)
{
  auto update_start = Clock::now();
  std::vector<double> sum_local, min_local, max_local;
  std::vector<BatchedObservable> sum_obs, min_obs, max_obs;

  auto append_local = [](std::vector<double>& local,
                         std::vector<BatchedObservable>& obs_list,
                         const Teuchos::RCP<Observable>& obs,
                         int start_loc,
                         const std::vector<double>& value) {
    BatchedObservable item{ obs, start_loc, local.size() };
    obs_list.emplace_back(item);
    local.insert(local.end(), value.begin(), value.end());
  };

  int loc_start = 0;
  auto local_start = Clock::now();
  std::size_t local_index = 0;
  std::size_t updated_count = 0;
  std::size_t skipped_count = 0;
  std::size_t local_value_count = 0;
  double slowest_seconds = -std::numeric_limits<double>::infinity();
  std::size_t slowest_index = 0;
  Teuchos::RCP<Observable> slowest_obs;
  double next_progress_seconds = timing_detail_progress_seconds_;

  for (auto& obs : observables_) {
    bool update_this = !time_integrated_only || obs->is_time_integrated();
    if (update_this) {
      if (timing_detail_enabled_ && comm_->MyPID() == 0) {
        double elapsed = ElapsedSeconds(local_start);
        bool interval_report = timing_detail_interval_ > 0 && local_index > 0 &&
                               local_index % timing_detail_interval_ == 0;
        bool time_report = timing_detail_progress_seconds_ > 0. && elapsed >= next_progress_seconds;
        if (interval_report || time_report) {
          std::cout << "[obs][timing-detail] file=\"" << filename_
                    << "\" phase=\"local progress\" call=" << timing_call_count_
                    << " obs_index=" << local_index << "/" << observables_.size()
                    << " elapsed=" << elapsed << " s next_obs=\"" << obs->get_name()
                    << "\" variable=\"" << obs->get_variable() << "\" region=\""
                    << obs->get_region() << "\" location=\"" << obs->get_location()
                    << "\" reduction=\"" << obs->get_reduction() << "\"" << std::endl;
          while (timing_detail_progress_seconds_ > 0. && elapsed >= next_progress_seconds) {
            next_progress_seconds += timing_detail_progress_seconds_;
          }
        }
      }

      std::vector<double> local_value;
      auto obs_start = Clock::now();
      bool updated = obs->UpdateLocal(S, local_value);
      double obs_seconds = ElapsedSeconds(obs_start);

      if (obs_seconds > slowest_seconds) {
        slowest_seconds = obs_seconds;
        slowest_index = local_index;
        slowest_obs = obs;
      }

      if (timing_detail_enabled_ && obs_seconds >= timing_detail_slow_seconds_ &&
          comm_->MyPID() == 0) {
        std::cout << "[obs][timing-detail] file=\"" << filename_
                  << "\" phase=\"slow observable local\" call=" << timing_call_count_
                  << " obs_index=" << local_index << " seconds=" << obs_seconds
                  << " vectors=" << obs->get_num_vectors() << " name=\"" << obs->get_name()
                  << "\" variable=\"" << obs->get_variable() << "\" region=\""
                  << obs->get_region() << "\" location=\"" << obs->get_location()
                  << "\" reduction=\"" << obs->get_reduction() << "\"" << std::endl;
      }

      if (updated) {
        ++updated_count;
        local_value_count += local_value.size();
        switch (obs->get_parallel_reduction()) {
          case Observable::ParallelReduction::SUM:
            append_local(sum_local, sum_obs, obs, loc_start, local_value);
            break;
          case Observable::ParallelReduction::MINIMUM:
            append_local(min_local, min_obs, obs, loc_start, local_value);
            break;
          case Observable::ParallelReduction::MAXIMUM:
            append_local(max_local, max_obs, obs, loc_start, local_value);
            break;
          default:
            AMANZI_ASSERT(false);
            break;
        }
      } else if (obs->is_time_integrated()) {
        ++skipped_count;
        for (int i = 0; i != obs->get_num_vectors(); ++i) observation[loc_start + i] = 0.;
      }
    }
    loc_start += obs->get_num_vectors();
    ++local_index;
  }

  if (timing_enabled_ && comm_->MyPID() == 0 && slowest_obs != Teuchos::null) {
    std::cout << "[obs][timing] file=\"" << filename_
              << "\" phase=\"local observable summary\" call=" << timing_call_count_
              << " updated=" << updated_count << " skipped=" << skipped_count
              << " local_values=" << local_value_count << " slowest=" << slowest_seconds
              << " s slowest_index=" << slowest_index << " slowest_name=\""
              << slowest_obs->get_name() << "\" slowest_variable=\"" << slowest_obs->get_variable()
              << "\" slowest_region=\"" << slowest_obs->get_region() << "\" slowest_location=\""
              << slowest_obs->get_location() << "\" slowest_reduction=\""
              << slowest_obs->get_reduction() << "\"" << std::endl;
  }
  PrintTiming_("local observable evaluation",
               ElapsedSeconds(local_start),
               sum_obs.size() + min_obs.size() + max_obs.size());

  auto finalize_sum = [&](std::vector<double>& local,
                          const std::vector<BatchedObservable>& obs_list) {
    if (local.empty()) return;
    std::vector<double> global(local.size());
    auto phase_start = Clock::now();
    comm_->SumAll(local.data(), global.data(), local.size());
    PrintTiming_("mpi sum reductions", ElapsedSeconds(phase_start), local.size());

    phase_start = Clock::now();
    for (const auto& item : obs_list) {
      int n = item.obs->get_reduction_size();
      std::vector<double> value(global.begin() + item.offset, global.begin() + item.offset + n);
      item.obs->UpdateGlobal(S, value, observation, item.start_loc);
    }
    PrintTiming_("sum reduction postprocess", ElapsedSeconds(phase_start), obs_list.size());
  };

  auto finalize_min = [&](std::vector<double>& local,
                          const std::vector<BatchedObservable>& obs_list) {
    if (local.empty()) return;
    std::vector<double> global(local.size());
    auto phase_start = Clock::now();
    comm_->MinAll(local.data(), global.data(), local.size());
    PrintTiming_("mpi min reductions", ElapsedSeconds(phase_start), local.size());

    phase_start = Clock::now();
    for (const auto& item : obs_list) {
      int n = item.obs->get_reduction_size();
      std::vector<double> value(global.begin() + item.offset, global.begin() + item.offset + n);
      item.obs->UpdateGlobal(S, value, observation, item.start_loc);
    }
    PrintTiming_("min reduction postprocess", ElapsedSeconds(phase_start), obs_list.size());
  };

  auto finalize_max = [&](std::vector<double>& local,
                          const std::vector<BatchedObservable>& obs_list) {
    if (local.empty()) return;
    std::vector<double> global(local.size());
    auto phase_start = Clock::now();
    comm_->MaxAll(local.data(), global.data(), local.size());
    PrintTiming_("mpi max reductions", ElapsedSeconds(phase_start), local.size());

    phase_start = Clock::now();
    for (const auto& item : obs_list) {
      int n = item.obs->get_reduction_size();
      std::vector<double> value(global.begin() + item.offset, global.begin() + item.offset + n);
      item.obs->UpdateGlobal(S, value, observation, item.start_loc);
    }
    PrintTiming_("max reduction postprocess", ElapsedSeconds(phase_start), obs_list.size());
  };

  finalize_sum(sum_local, sum_obs);
  finalize_min(min_local, min_obs);
  finalize_max(max_local, max_obs);

  PrintTiming_("update observations total", ElapsedSeconds(update_start), num_total_);
}


void
UnstructuredObservations::PrintTiming_(const std::string& phase,
                                       double seconds,
                                       std::size_t size)
{
  if (!timing_enabled_ || comm_ == Teuchos::null) return;

  if (timing_mpi_enabled_) {
    double min_seconds = 0.;
    double max_seconds = 0.;
    double sum_seconds = 0.;
    comm_->MinAll(&seconds, &min_seconds, 1);
    comm_->MaxAll(&seconds, &max_seconds, 1);
    comm_->SumAll(&seconds, &sum_seconds, 1);

    double local_size = static_cast<double>(size);
    double max_size = 0.;
    comm_->MaxAll(&local_size, &max_size, 1);

    if (comm_->MyPID() == 0) {
      std::cout << "[obs][timing] file=\"" << filename_ << "\" phase=\"" << phase
                << "\" call=" << timing_call_count_ << " min/mean/max="
                << min_seconds << "/" << sum_seconds / comm_->NumProc() << "/" << max_seconds
                << " s size_max=" << max_size << std::endl;
    }
  } else if (comm_->MyPID() == 0) {
    std::cout << "[obs][timing] file=\"" << filename_ << "\" phase=\"" << phase
              << "\" call=" << timing_call_count_ << " rank0=" << seconds
              << " s size=" << size << std::endl;
  }
  ++timing_call_count_;
}


//
// Note this should only be called on one rank
//
// Note also that this (along with Write_) may become a separate class for
// different file types (e.g. text vs netcdf)
//
void
UnstructuredObservations::InitFile_(const Teuchos::Ptr<const State>& S)
{
  if (portable_filename(filename_)) {
    fid_ = std::make_unique<std::ofstream>(filename_.c_str());

    *fid_ << "# Observation File: " << filename_ << " column names:" << std::endl
          << "# -----------------------------------------------------------------------------"
          << std::endl
          << "# Observation Name: time [" << time_unit_ << "]" << std::endl;

    for (const auto& obs : observables_) {
      *fid_ << "# -----------------------------------------------------------------------------"
            << std::endl
            << "# Observation Name: " << obs->get_name() << std::endl
            << "# Region: " << obs->get_region() << std::endl
            << "# Reduction: " << obs->get_reduction() << std::endl;
      if (!obs->get_modifier().empty()) {
        *fid_ << "# Modifier:" << std::endl << "#   " << obs->get_modifier() << std::endl;
      }
      *fid_ << "# Variable: " << obs->get_variable() << std::endl
            << "# Number of Vectors: " << obs->get_num_vectors() << std::endl;

      if (obs->get_degree_of_freedom() >= 0)
        *fid_ << "# DoF: " << obs->get_degree_of_freedom() << std::endl;
    }
    *fid_ << "# ============================================================================="
          << std::endl;
    *fid_ << "\"time [" << time_unit_ << "]\"";
    for (const auto& obs : observables_) {
      if (obs->get_num_vectors() > 1) {
        auto subfield_names = S->GetRecordSet(obs->get_variable()).subfieldnames();
        std::vector<std::string> default_subfieldnames;
        if (!subfield_names) {
          for (int i = 0; i != obs->get_num_vectors(); ++i)
            default_subfieldnames.emplace_back(std::string("dof ") + std::to_string(i));
          subfield_names = &default_subfieldnames;
        }

        if (obs->get_degree_of_freedom() >= 0) {
          *fid_ << delimiter_ << "\"" << obs->get_name() << " "
                << (*subfield_names)[obs->get_degree_of_freedom()] << "\"";
        } else {
          for (int i = 0; i != obs->get_num_vectors(); ++i) {
            *fid_ << delimiter_ << "\"" << obs->get_name() << " " << (*subfield_names)[i] << "\"";
          }
        }
      } else {
        *fid_ << delimiter_ << "\"" << obs->get_name() << "\"";
      }
    }
    *fid_ << std::endl << std::scientific;
    fid_->precision(12);
  } else {
    Errors::Message msg;
    msg << "Invalid filename for observation: \"" << filename_ << "\"";
    Exceptions::amanzi_throw(msg);
  }
}


void
UnstructuredObservations::Write_(double time, const std::vector<double>& obs)
{
  if (fid_.get()) {
    *fid_ << time;
    for (auto val : obs) *fid_ << delimiter_ << val;
    *fid_ << std::endl;
    ++count_;
    if (count_ % interval_ == 0) fid_->flush();
  }
}


// It's not clear to me that this is necessary -- it seems that ofstream's
// destructor SHOULD flush (as in fclose), but maybe it doesn't?  Better safe
// than sorry...
void
UnstructuredObservations::Flush()
{
  if (fid_.get() ) fid_->flush();
}


bool
portable_name(const std::string& name)
{
  return !(name.empty() && (name == "." || name == ".."));
}


bool
portable_filename(const std::string& filename)
{
  std::string::size_type pos;
  return portable_name(filename) && filename != "." && filename != ".." &&
         ((pos = filename.find('.')) == std::string::npos ||
          (filename.find('.', pos + 1) == std::string::npos && (pos + 5) > filename.size()));
}

} // namespace Amanzi
