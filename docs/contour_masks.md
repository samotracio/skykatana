# Arbitrary contour masks

Use `build_contour_mask()` when a catalog-level detection algorithm supplies
closed boundaries in sky coordinates, rather than analytic circles or ellipses.
The input is a list of NumPy arrays, one per contour, with shape `(N, 2)` and
columns RA and Dec in ICRS degrees. Vertices must follow the boundary in order;
there is no need to repeat the first vertex at the end. Convex and concave
simple contours are supported. Holes, self-intersections and multiple intensity
levels are outside the supported input contract. The routine does not attempt
to detect or repair self-intersections or degenerate polygons.

```python
import numpy as np
from skykatana import SkyMaskPipe

contours = [
    np.array([[53.0, -28.0], [53.2, -28.0], [53.2, -27.9],
              [53.1, -27.9], [53.1, -27.8], [53.0, -27.8]]),
    np.array([[53.4, -28.0], [53.6, -28.0], [53.5, -27.8]]),
]
mkp = SkyMaskPipe(order_cov=5, order_out=14)
mkp.build_contour_mask(contours, bit_packed=True,
                       output_stage="reflectionmask")
print(mkp.stage_meta("reflectionmask"))
```

The default sparse order is 14 (approximately 12.9 arcsec characteristic
pixel size); raise it for narrow features. `order_cov=None` inherits the
pipeline coverage order. `bit_packed=False` is the default, as for the
existing geometry builders. Bit-packed maps require at least two orders
between coverage and sparse resolution.

The contours are interpreted as spherical polygons with great-circle edges
between successive vertices. MOCPy's native coverage convention includes
boundary cells; the mask is a finite-resolution approximation to the input
geometry. Overlaps are combined by union, not counted twice. RA is wrapped to
[0, 360) degrees; an empty input list produces an empty stage.

The default output name is `contourmask`. To exclude the contaminated regions
from an already existing footprint, subtract the contour stage:

```python
mkp.combine(positive=["footmask"], negative=["reflectionmask"])
```

The new stage works with the standard pipeline visualization, serialization
and mask-combination methods. No image data are required. `n_threads` and
`chunk_size` control MOCPy batching (defaults 4 and 1000); each polygon MOC is
flattened individually and written into the map, avoiding an all-contours
pixel array. Peak memory still depends on the largest individual contour and
allocated HealSparse coverage blocks. The intended workload is about 100 deg²
per invocation, but this is not a hard limit.

For an interactive demonstration, see `notebooks/example_contours.ipynb` in
the repository.
