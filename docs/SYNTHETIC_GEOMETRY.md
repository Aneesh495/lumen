# Synthetic native geometry verification

This bounded offline preview exercises the existing Lumen Mojo mathematical primitives without loading images, captured scenes, camera files, or external data. Its cases combine three exact quarter-turn orientations, five finite quaternion coefficient scales, and five covariance scales. Every row includes the rotated basis vector, analytic screen-plane covariance, two normalized eigenvalues, three normalized inverse entries, and a Gaussian response at one standard deviation.

```sh
mojo -I . tests/synthetic_geometry_receipt.mojo
python3 scripts/verify_synthetic_geometry.py --archive lumen-geometry-source.zip
```

The verifier checks all 75 cases against a literal closed-form oracle, compiles the actual native preview into an executable in an extracted source-only package, reruns five existing native suites there, and rejects three deliberately incorrect finite transcripts. The optional source archive is created only after verification and does not overwrite existing files. It is a geometry subsystem, not a complete renderer distribution or a measured reconstruction-quality claim. All supported inputs and outputs in this preview are synthetic and representable.
