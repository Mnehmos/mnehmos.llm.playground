import Lake
open Lake DSL

package «cie_neon_urd06» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

require «cie_fv02» from "../../cie_neon_glm01/lean/cie_fv02"

@[default_target]
lean_lib «CIE_NEON_URD06» where
  roots := #[`CIE_NEON_URD06]
