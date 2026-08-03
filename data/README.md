# Data setup

This repository includes code only. The dataset is not redistributed here.

Obtain authorized copies of:

- `off_fid_transients_ecc.npy`
- `on_fid_transients_ecc.npy`

Each on-disk array must be complex-valued and have shape `(33, 2048, 160)`:
`(subject, time_point, transient)`. The loader validates shape, matching
OFF/ON dimensions, complex dtype, and finite values, then applies exactly one
transpose to return `(33, 160, 2048)`:
`(subject, transient, time_point)`.

Pass paths explicitly to the command-line scripts. Do not commit the arrays.
Users should obtain the data from an appropriate authorized source and follow
the source's access, use, and redistribution terms.

## Dataset citation

The project uses data associated with the Big GABA dataset family:

> Mikkelsen, M., Barker, P. B., Bhattacharyya, P. K., et al. (2017). Big GABA:
> Edited MR spectroscopy at 24 research sites. *NeuroImage, 159*, 32-45.

This citation identifies the original Big GABA dataset family. This repository
does not independently verify that the two prepared NumPy arrays are an exact,
unaltered release from that publication. Users should confirm the provenance
and required citation of their authorized copies with the data provider.
