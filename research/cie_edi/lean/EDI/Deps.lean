/- Theorem dependency listing: `lake env lean EDI/Deps.lean`.
   For every theorem in namespace `EDI`, the `EDI` declarations its proof term
   uses directly (definitions and lemmas), sorted. -/
import Lean
import EDI
open Lean Elab Command

elab "#edi_deps" : command => do
  let env ← getEnv
  let mut out : Array String := #[]
  for (n, ci) in env.constants.map₁.toList do
    if (`EDI).isPrefixOf n && !n.isInternal then
      if let .thmInfo t := ci then
        let used := t.value.getUsedConstants.filter fun c => (`EDI).isPrefixOf c && !c.isInternal && c != n
        let used := (used.map toString).qsort (· < ·) |>.toList.eraseDups
        out := out.push s!"{n} <- {used}"
  for l in out.qsort (· < ·) do logInfo l

#edi_deps
