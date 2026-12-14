#pragma once
#ifndef HERMES_PRECON_HOOKS_H
#define HERMES_PRECON_HOOKS_H

#include <bout/bout_types.hxx>
#include <functional>

namespace hermes {
/// Set by Hermes::init, so that a component's preconditioner can evaluate the
/// full RHS at a perturbed state (exact Jacobian-vector products)
struct PreconHooks {
  std::function<int()> size;
  std::function<void(BoutReal*)> save_vars, load_vars, save_derivs, load_derivs;
  std::function<void(BoutReal)> rhs;
};
inline PreconHooks& preconHooks() {
  static PreconHooks hooks;
  return hooks;
}
} // namespace hermes

#endif
