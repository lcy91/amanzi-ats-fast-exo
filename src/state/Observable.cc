/*
  Copyright 2010-202x held jointly by participating institutions.
  Amanzi is released under the three-clause BSD License.
  The terms of use and "as is" disclaimer for this license are
  provided in the top-level COPYRIGHT file.

  Authors: Ethan Coon (ecoon@lanl.gov)
*/

/*

This class calculates the actual observation value.

*/

#include <cmath>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <regex>

#include "mpi.h"
#include "Key.hh"
#include "errors.hh"
#include "Key.hh"
#include "Mesh.hh"
#include "Function.hh"
#include "FunctionFactory.hh"

// Amanzi::State
#include "Evaluator.hh"
#include "Observable.hh"
#include "State.hh"

namespace Amanzi {

namespace Impl {

double
ObservableExtensiveSum(double a, double b, double vol)
{
  return a + b;
}
double
ObservableIntensiveSum(double a, double b, double vol)
{
  return a + b * vol;
}
double
ObservableMin(double a, double b, double vol)
{
  return std::min(a, b);
}
double
ObservableMax(double a, double b, double vol)
{
  return std::max(a, b);
}

bool
EnvFlagEnabledByDefault(const char* name)
{
  const char* env = std::getenv(name);
  if (env == nullptr) return true;

  std::string value(env);
  return !(value.empty() || value == "0" || value == "false" || value == "FALSE" ||
           value == "off" || value == "OFF");
}

} // namespace Impl

const double Observable::nan = std::numeric_limits<double>::quiet_NaN();

Observable::Observable(Teuchos::ParameterList& plist)
  : comm_(Teuchos::null),
    old_time_(nan),
    has_eval_(false),
    has_data_(false),
    geometry_cache_enabled_(Impl::EnvFlagEnabledByDefault("ATS_OBS_CACHE_GEOMETRY")),
    geometry_cache_valid_(false),
    geometry_cache_entity_(AmanziMesh::Entity_kind::CELL)
{
  // process the spec
  name_ = Keys::cleanPListName(plist.name());
  variable_ = plist.get<std::string>("variable");
  region_ = plist.get<std::string>("region");
  location_ = plist.get<std::string>("location name", "cell");
  tag_ = Tag(plist.get<std::string>("tag", Tags::DEFAULT.get()));

  // Note: -1 here means either take it from the physics if possible, or if
  // this variable is not in the physics, instead will default to 1.
  num_vectors_ = plist.get<int>("number of vectors", -1);
  dof_ = plist.get<int>("degree of freedom", -1);

  if (num_vectors_ > 0 && num_vectors_ < dof_) {
    Errors::Message msg;
    msg << "Observable \"" << name_ << "\": inconsistent request of degree of freedom " << dof_
        << " for a vector with only " << num_vectors_ << " degrees of freedom.";
    Exceptions::amanzi_throw(msg);
  }

  time_integrated_ = plist.get<bool>("time integrated", false);

  // reduction combines values across the region
  // deprecate "functional" --> "reduction"
  if (!plist.isParameter("reduction") && plist.isParameter("functional"))
    plist.set<std::string>("reduction", plist.get<std::string>("functional"));
  reduction_ = plist.get<std::string>("reduction");
  if (reduction_ == "point" || reduction_ == "integral" || reduction_ == "average") {
    reducer_ = &Impl::ObservableIntensiveSum;
  } else if (reduction_ == "extensive integral") {
    reducer_ = &Impl::ObservableExtensiveSum;
  } else if (reduction_ == "minimum") {
    reducer_ = &Impl::ObservableMin;
  } else if (reduction_ == "maximum") {
    reducer_ = &Impl::ObservableMax;
  } else {
    Errors::Message msg;
    msg << "Observable: unrecognized reduction " << reduction_;
    Exceptions::amanzi_throw(msg);
  }

  // function modifies the values
  if (plist.isSublist("modifier")) {
    FunctionFactory fac;
    modifier_ = Teuchos::rcp(fac.Create(plist.sublist("modifier")));

    // convert the list to a string for printing in the file, so there is some
    // hope of tracibility
    std::stringstream stream;
    plist.sublist("modifier").print(stream);
    modifier_str_ = stream.str();
    modifier_str_ = std::regex_replace(modifier_str_, std::regex("\n"), "\n#   ");
  }

  // hack to orient flux to outward-normal along a boundary only
  flux_normalize_ = plist.get<bool>("direction normalized flux", false);
  if (flux_normalize_ && location_ != "face") {
    Errors::Message msg;
    msg << "Observable \"" << name_
        << "\": \"direction normalized flux direction\" may only be used with location \"face\"";
    Exceptions::amanzi_throw(msg);
  }
  if (flux_normalize_) {
    if (plist.isParameter("direction normalized flux direction")) {
      Teuchos::Array<double> direction =
        plist.get<Teuchos::Array<double>>("direction normalized flux direction");
      if (direction.size() == 2) {
        double norm = std::sqrt(std::pow(direction[0], 2) + std::pow(direction[1], 2));
        direction_ =
          Teuchos::rcp(new AmanziGeometry::Point(direction[0] / norm, direction[1] / norm));
      } else if (direction.size() == 3) {
        double norm = std::sqrt(std::pow(direction[0], 2) + std::pow(direction[1], 2) +
                                std::pow(direction[2], 2));
        direction_ = Teuchos::rcp(
          new AmanziGeometry::Point(direction[0] / norm, direction[1] / norm, direction[2] / norm));
      } else {
        Errors::Message msg;
        msg << "Observable \"" << name_
            << "\": \"direction normalized flux direction\" cannot have dimension "
            << (int)direction.size() << ", must be 2 or 3.";
        Exceptions::amanzi_throw(msg);
      }
    } else if (plist.isParameter("direction normalized flux relative to region")) {
      flux_normalize_region_ =
        plist.get<std::string>("direction normalized flux relative to region");
    }
  }
}


void
Observable::Setup(const Teuchos::Ptr<State>& S)
{
  // Do we participate in this communicator?
  if (comm_ == Teuchos::null) return;

  // We may be in the comm, but not have this variable.
  Teuchos::RCP<const AmanziMesh::Mesh> mesh;
  Key domain = Keys::getDomain(variable_);
  KeyTriple ds_names;
  if (Keys::splitDomainSet(variable_, ds_names) && (std::get<1>(ds_names) == "*")) {
    // is a domain set -- create a lifted eval for a new variable
    variable_ = Keys::getKey(std::get<0>(ds_names), std::get<2>(ds_names));

    // on the domain set's reference mesh
    auto ds = S->GetDomainSet(std::get<0>(ds_names));
    mesh = ds->getReferencingParent();
    AMANZI_ASSERT(mesh != Teuchos::null);

    if (!S->HasEvaluatorList(variable_)) {
      // create a lifted evaluator
      Teuchos::ParameterList& eval_list = S->GetEvaluatorList(variable_);
      eval_list.set<std::string>("evaluator type", "subgrid aggregate evaluator");
      eval_list.set<std::string>("source domain name", domain);
      eval_list.set("visualize", false);  // turn off vis -- this is unnecessary
      eval_list.set("checkpoint", false); // turn off checkpoint -- this is unnecessary
    }
  } else {
    // not a domain set, just use as normal
    if (!S->HasMesh(domain) ) return;
    mesh = S->GetMesh(domain);
  }

  // If we have gotten to this point, we must have data
  has_data_ = true;

  // does the observed quantity have an evaluator?  Or can we make one? Note
  // that a non-evaluator based observation must already have been created by
  // PKs by now, because PK->Setup() has already been run.
  if (!S->HasRecord(variable_, tag_)) {
    // not yet created, require evaluator
    S->RequireEvaluator(variable_, tag_);
    has_eval_ = true;
  } else {
    // does it have an evaluator or can we make one?
    if (S->HasEvaluatorList(variable_)) {
      S->RequireEvaluator(variable_, tag_);
      has_eval_ = true;
    } else {
      has_eval_ = false;
    }
  }

  // try to set requirements on the field, if they are not already set
  if (!S->HasRecord(variable_, tag_)) {
    // require the field, aliases are ok here
    auto& cvs = S->Require<CompositeVector, CompositeVectorSpace>(variable_, tag_, "", true);

    // we have to set the mesh now -- assume it is provided by the domain
    cvs.SetMesh(mesh);

    // was num_vectors set?  if not use default of 1
    if (num_vectors_ < 0) num_vectors_ = 1;
    if (num_vectors_ < dof_) {
      Errors::Message msg;
      msg << "Observable \"" << name_ << "\": inconsistent request of degree of freedom " << dof_
          << " for a vector with only " << num_vectors_ << " degrees of freedom.";
      Exceptions::amanzi_throw(msg);
    }

    // require the component on location_ with num_vectors_
    cvs.AddComponent(location_, AmanziMesh::createEntityKind(location_), num_vectors_);
  }

  // communicate so that all ranks know number of vectors
  int num_vectors_local = num_vectors_;
  comm_->MaxAll(&num_vectors_local, &num_vectors_, 1);
}


void
Observable::FinalizeStructure(const Teuchos::Ptr<State>& S)
{
  // if we don't have a communicator, we can't participate in this
  if (comm_ == Teuchos::null) return;

  // one last check that the structure is all set up and consistent
  if (has_data_ && num_vectors_ < 0) {
    const auto& field = S->Get<CompositeVector>(variable_, tag_);

    if (!field.HasComponent(location_)) {
      Errors::Message msg;
      msg << "Observable: \"" << name_ << "\" uses variable \"" << variable_
          << "\" but this field does not have the observed component \"" << location_ << "\"";
      Exceptions::amanzi_throw(msg);
    } else {
      num_vectors_ = field.NumVectors(location_);
    }

    if (num_vectors_ < dof_) {
      Errors::Message msg;
      msg << "Observable \"" << name_ << "\": inconsistent request of degree of freedom " << dof_
          << " for a vector with only " << num_vectors_ << " degrees of freedom.";
      Exceptions::amanzi_throw(msg);
    }

    // communicate so that all ranks know number of vectors
    int num_vectors_local = num_vectors_;
    comm_->MaxAll(&num_vectors_local, &num_vectors_, 1);
  }

  // must communicate the number of vectors so that all in comm have the right
  // size and get_num_vectors() is valid
  int num_vectors_l(num_vectors_);
  comm_->MaxAll(&num_vectors_l, &num_vectors_, 1);
}


Observable::ParallelReduction
Observable::get_parallel_reduction() const
{
  if (reduction_ == "minimum") return ParallelReduction::MINIMUM;
  if (reduction_ == "maximum") return ParallelReduction::MAXIMUM;
  return ParallelReduction::SUM;
}


void
Observable::BuildGeometryCache_(const Teuchos::RCP<const AmanziMesh::Mesh>& mesh,
                                AmanziMesh::Entity_kind entity)
{
  geometry_cache_ids_.clear();
  geometry_cache_weights_.clear();
  geometry_cache_signs_.clear();
  geometry_cache_entity_ = entity;

  auto ids = mesh->getSetEntities(region_, entity, AmanziMesh::Parallel_kind::OWNED);
  geometry_cache_ids_.reserve(ids.size());
  geometry_cache_weights_.reserve(ids.size());
  geometry_cache_signs_.reserve(ids.size());

  std::vector<AmanziMesh::Entity_ID> flux_normalize_cells;
  if (entity == AmanziMesh::Entity_kind::FACE && flux_normalize_ && !direction_.get() &&
      !flux_normalize_region_.empty()) {
    auto cell_ids = mesh->getSetEntities(flux_normalize_region_,
                                         AmanziMesh::Entity_kind::CELL,
                                         AmanziMesh::Parallel_kind::ALL);
    flux_normalize_cells.reserve(cell_ids.size());
    for (auto id : cell_ids) flux_normalize_cells.emplace_back(id);
  }

  for (auto id : ids) {
    double weight = 1.;
    double sign = 1.;

    if (entity == AmanziMesh::Entity_kind::CELL) {
      weight = mesh->getCellVolume(id);

    } else if (entity == AmanziMesh::Entity_kind::FACE) {
      weight = mesh->getFaceArea(id);

      if (flux_normalize_) {
        if (direction_.get()) {
          AmanziGeometry::Point normal = mesh->getFaceNormal(id);
          sign = (normal * (*direction_)) / AmanziGeometry::norm(normal);

        } else if (!flux_normalize_region_.empty()) {
          auto cells = mesh->getFaceCells(id);
          AmanziMesh::Entity_ID c = -1;
          for (const auto& cc : cells) {
            if (std::find(flux_normalize_cells.begin(), flux_normalize_cells.end(), cc) !=
                flux_normalize_cells.end()) {
              c = cc;
              break;
            }
          }
          if (c < 0) {
            Errors::Message msg;
            msg << "Observeable on face region \"" << region_
                << "\" flux normalized relative to volumetric region \"" << flux_normalize_region_
                << "\" but face " << mesh->getMap(AmanziMesh::Entity_kind::FACE, true).GID(id)
                << " does not border the volume region.";
            Exceptions::amanzi_throw(msg);
          }

          auto [faces, dirs] = mesh->getCellFacesAndDirections(c);
          int i = std::find(faces.begin(), faces.end(), id) - faces.begin();
          sign = dirs[i];

        } else {
          auto cells = mesh->getFaceCells(id);
          auto [faces, dirs] = mesh->getCellFacesAndDirections(cells[0]);
          int i = std::find(faces.begin(), faces.end(), id) - faces.begin();
          sign = dirs[i];
        }
      }
    }

    geometry_cache_ids_.emplace_back(id);
    geometry_cache_weights_.emplace_back(weight);
    geometry_cache_signs_.emplace_back(sign);
  }

  geometry_cache_valid_ = true;
}


void
Observable::AccumulateCachedVector_(const Epetra_MultiVector& subvec,
                                    AmanziMesh::Entity_kind entity,
                                    std::vector<double>& value)
{
  for (std::size_t n = 0; n != geometry_cache_ids_.size(); ++n) {
    auto id = geometry_cache_ids_[n];
    double weight = geometry_cache_weights_[n];
    double sign = geometry_cache_signs_[n];

    if (dof_ < 0) {
      for (int i = 0; i != get_num_vectors(); ++i) {
        double val = sign * subvec[i][id];
        if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
        value[i] = (*reducer_)(value[i], val, weight);
      }
    } else {
      double val = sign * subvec[dof_][id];
      if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
      value[0] = (*reducer_)(value[0], val, weight);
    }

    if (entity == AmanziMesh::Entity_kind::FACE) {
      value[get_num_vectors()] += std::abs(weight);
    } else {
      value[get_num_vectors()] += weight;
    }
  }
}


bool
Observable::UpdateLocal(const Teuchos::Ptr<State>& S, std::vector<double>& value)
{
  if (time_integrated_ && std::isnan(old_time_)) {
    old_time_ = S->get_time();
    return false;
  }

  // from this point forward, has_data_ may be true or false, but we know that
  // the comm is valid so we must participate in communication!  This deals
  // with the case of an observation not on comm's rank 0, but must be
  // communicated to rank 0 to write.  We do know that get_num_vectors() is valid though.
  AMANZI_ASSERT(get_num_vectors() >= 0);
  if (reduction_ == "minimum") {
    value.resize(get_num_vectors() + 1, 1.e20);
  } else if (reduction_ == "maximum") {
    value.resize(get_num_vectors() + 1, -1.e20);
  } else {
    value.resize(get_num_vectors() + 1, 0.);
  }

  // update the variable
  if (has_eval_) S->GetEvaluator(variable_, tag_).Update(*S, "observation");

  bool has_record = S->HasRecord(variable_, tag_);
  if (has_record && S->GetRecord(variable_, tag_).ValidType<double>()) {
    // scalars, just return the value
    value[0] = S->GetRecord(variable_, tag_).Get<double>();
    if (modifier_) value[0] = (*modifier_)(std::vector<double>(1, value[0]));
    value[1] = 1;

  } else if (has_record && S->GetRecord(variable_, tag_).ValidType<CompositeVector>()) {
    // vector field
    const auto& vec = S->GetRecord(variable_, tag_).Get<CompositeVector>();
    AMANZI_ASSERT(vec.HasComponent(location_));
    auto mesh = vec.Mesh();

    // get the region
    AmanziMesh::Entity_kind entity = AmanziMesh::createEntityKind(location_);

    // get the vector component
    const Epetra_MultiVector& subvec = *vec.ViewComponent(location_, false);

    if (geometry_cache_enabled_) {
      if (!geometry_cache_valid_ || geometry_cache_entity_ != entity) {
        BuildGeometryCache_(mesh, entity);
      }
      AccumulateCachedVector_(subvec, entity, value);

    } else if (entity == AmanziMesh::Entity_kind::CELL) {
      auto ids = mesh->getSetEntities(region_, entity, AmanziMesh::Parallel_kind::OWNED);
      for (auto id : ids) {
        double vol = mesh->getCellVolume(id);

        if (dof_ < 0) {
          for (int i = 0; i != get_num_vectors(); ++i) {
            double val = subvec[i][id];
            if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
            value[i] = (*reducer_)(value[i], val, vol);
          }
        } else {
          double val = subvec[dof_][id];
          if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
          value[0] = (*reducer_)(value[0], val, vol);
        }
        value[get_num_vectors()] += vol;
      }
    } else if (entity == AmanziMesh::Entity_kind::FACE) {
      auto ids = mesh->getSetEntities(region_, entity, AmanziMesh::Parallel_kind::OWNED);
      AmanziMesh::cEntity_ID_View flux_normalize_cells;
      if (flux_normalize_ && !direction_.get() && !flux_normalize_region_.empty()) {
        flux_normalize_cells = mesh->getSetEntities(flux_normalize_region_,
                                                    AmanziMesh::Entity_kind::CELL,
                                                    AmanziMesh::Parallel_kind::ALL);
      }

      for (auto id : ids) {
        double vol = mesh->getFaceArea(id);

        // hack to orient flux to outward-normal along a boundary only
        double sign = 1;
        if (flux_normalize_) {
          if (direction_.get()) {
            // normalize to the provided vector
            AmanziGeometry::Point normal = mesh->getFaceNormal(id);
            sign = (normal * (*direction_)) / AmanziGeometry::norm(normal);

          } else if (!flux_normalize_region_.empty()) {
            // which cell of the face is "inside" the volume
            auto cells = mesh->getFaceCells(id);
            AmanziMesh::Entity_ID c = -1;
            for (const auto& cc : cells) {
              if (std::find(flux_normalize_cells.begin(), flux_normalize_cells.end(), cc) !=
                  flux_normalize_cells.end()) {
                c = cc;
                break;
              }
            }
            if (c < 0) {
              Errors::Message msg;
              msg << "Observeable on face region \"" << region_
                  << "\" flux normalized relative to volumetric region \"" << flux_normalize_region_
                  << "\" but face "
                  << mesh->getMap(AmanziMesh::Entity_kind::FACE, true).GID(id)
                  << " does not border the volume region.";
              Exceptions::amanzi_throw(msg);
            }

            // normalize with respect to that cell's direction
            auto [faces, dirs] = mesh->getCellFacesAndDirections(c);
            int i = std::find(faces.begin(), faces.end(), id) - faces.begin();

            sign = dirs[i];

          } else {
            // normalize to outward normal
            auto cells = mesh->getFaceCells(id);
            auto [faces, dirs] = mesh->getCellFacesAndDirections(cells[0]);
            int i = std::find(faces.begin(), faces.end(), id) - faces.begin();
            sign = dirs[i];
          }
        }

        if (dof_ < 0) {
          for (int i = 0; i != get_num_vectors(); ++i) {
            double val = sign * subvec[i][id];
            if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
            value[i] = (*reducer_)(value[i], val, vol);
          }
        } else {
          double val = sign * subvec[dof_][id];
          if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
          value[0] = (*reducer_)(value[0], val, vol);
        }
        value[get_num_vectors()] += std::abs(vol);
      }
    } else if (entity == AmanziMesh::Entity_kind::NODE) {
      auto ids = mesh->getSetEntities(region_, entity, AmanziMesh::Parallel_kind::OWNED);
      for (auto id : ids) {
        double vol = 1.0;

        if (dof_ < 0) {
          for (int i = 0; i != get_num_vectors(); ++i) {
            double val = subvec[i][id];
            if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
            value[i] = (*reducer_)(value[i], val, vol);
          }
        } else {
          double val = subvec[dof_][id];
          if (modifier_) val = (*modifier_)(std::vector<double>(1, val));
          value[0] = (*reducer_)(value[0], val, vol);
        }
        value[get_num_vectors()] += vol;
      }
    }
  }
  return true;
}


void
Observable::UpdateGlobal(const Teuchos::Ptr<State>& S,
                         const std::vector<double>& global_value,
                         std::vector<double>& data,
                         int start_loc)
{
  std::vector<double> value(global_value);
  if (reduction_ == "point" || reduction_ == "integral" || reduction_ == "average" ||
      reduction_ == "extensive integral") {
    if (global_value[get_num_vectors()] > 0) {
      if (reduction_ == "point" || reduction_ == "average") {
        for (int i = 0; i != get_num_vectors(); ++i) {
          value[i] = global_value[i] / global_value[get_num_vectors()];
        }
      } else if (reduction_ == "integral" || reduction_ == "extensive integral") {
        for (int i = 0; i != get_num_vectors(); ++i) {
          value[i] = global_value[i];
        }
      }
    } else {
      for (int i = 0; i != get_num_vectors(); ++i) {
        value[i] = nan;
      }
    }
  } else if (reduction_ == "minimum") {
    value = global_value;
  } else if (reduction_ == "maximum") {
    value = global_value;
  } else {
    AMANZI_ASSERT(false);
  }

  // copy back from value into the data array
  for (int i = 0; i != get_num_vectors(); ++i) {
    data[start_loc + i] = value[i];
  }

  // factor of dt for time integration
  if (time_integrated_) {
    double dt = S->get_time() - old_time_;
    old_time_ = S->get_time();
    for (int i = 0; i != get_num_vectors(); ++i) {
      data[start_loc + i] *= dt;
    }
  }
}


void
Observable::Update(const Teuchos::Ptr<State>& S, std::vector<double>& data, int start_loc)
{
  // if we don't have a communicator, we do not participate, so leave the value at NaN
  if (comm_ == Teuchos::null) return;

  std::vector<double> value;
  if (!UpdateLocal(S, value)) {
    if (time_integrated_) {
      for (int i = 0; i != get_num_vectors(); ++i) data[start_loc + i] = 0.;
    }
    return;
  }

  std::vector<double> global_value(value);
  switch (get_parallel_reduction()) {
    case ParallelReduction::SUM:
      comm_->SumAll(value.data(), global_value.data(), value.size());
      break;
    case ParallelReduction::MINIMUM:
      comm_->MinAll(value.data(), global_value.data(), value.size() - 1);
      break;
    case ParallelReduction::MAXIMUM:
      comm_->MaxAll(value.data(), global_value.data(), value.size() - 1);
      break;
    default:
      AMANZI_ASSERT(false);
      break;
  }

  UpdateGlobal(S, global_value, data, start_loc);
}

} // namespace Amanzi
