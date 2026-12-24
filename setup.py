from setuptools import find_packages, setup

setup(
    name="cellpatcher",
    version="0.12.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    # The settings defaults (Spec ADR 0011), the pin of the vendored settings module and the entry's
    # declaration (Spec ADR 0007).
    # The consumer manifest (Spec ADR 0009) is read by preprocessing as data.
    package_data={
        "cellpatcher": ["defaults.toml", "_brick_settings.PIN", "entry_settings.json", "morphobricks_consumer.toml"]
    },
    # The entry on a validated run folder: cellpatcher run | check | settings (Spec ADR 0007).
    # The consumer entry point is named by the consumer ID, its value is the top-level package (ADR 0009 CM1).
    entry_points={
        "console_scripts": ["cellpatcher = cellpatcher.cli:main"],
        "morphobricks.consumers": ["cellpatcher = cellpatcher"],
    },
    python_requires=">=3.11",
    install_requires=[
        "numpy>=2.0",
        "scipy",
        "tifffile",
        "imageio",
        # The MorphoBricks preprocessing brick: image discovery and names
        # (position_id, D85), mask pairing and header checks, plane statistics,
        # manifests and the shared D86 rules (labels, identity text, source
        # checks). Pinned to its tag and raised deliberately; the ``zarr`` extra
        # below adds its OME-Zarr reader at the same tag. v0.6.0 is Spec ADR 0005
        # steps 2 and 2b (resolver contract v3, RunInputs.read_objects, the
        # conversion helpers); v0.6.1 fixes the checked-fingerprint race; v0.7.0
        # adds RunStoppedError / RunReportUnreadableError for a stopped run (#322); v0.8.0
        # reads large tiled images by window, makes imagecodecs a required dependency (installed
        # with it) and refuses TIFF codecs without a measured memory bound (no format change).
        # v0.9.0 requires normalization v0.8.0 (the tag v0.8.0 of preprocessing still requires v0.7.1).
        # v0.9.1 is a patch release (Cellpose and Register fixes in its notebooks, no format change);
        # it pins normalization v0.8.0, as v0.9.0 does.
        # v0.10.0 (the wave of Spec ADRs 0007, 0008, 0011 and 0012): run manifest version 6 with the
        # plane-histogram table in Parquet, the shared repeat groups, fit_scaling and border_labels.
        # Pin set P (the release candidates installed together): main after the alpha
        # v0.12.0a1, commit 30a58a1 (it pins normalization v0.12.1), replaced by the release tag v0.12.0.
        "morphobricks-preprocessing @ git+https://github.com/CellMigrationLab/"
        "morphobricks-preprocessing@30a58a105540a3d6ffb97d768e1302532cb99c95",
        # CellPatcher imports the normalization brick directly (plane histograms,
        # the plane table, pooling, normalization parameters, SINGLE, the scope words), so it
        # declares it (owner decision D-h; tests/test_dependency_pins.py). v0.7.0 added
        # regions.check_region and contracts.refuse_resolver_version (Spec ADR 0005);
        # v0.7.1 writes a signed zero as 0.0 (no API or message change); v0.8.0 is additive:
        # time_series, plus an underflow fix. v0.9.0 (Spec ADR 0011) has the shared scope words
        # biological_repeat | fov | plane | patch, default biological_repeat, and reads image as
        # fov. It is ahead of the tag preprocessing v0.9.1 pins (v0.8.0) until preprocessing
        # re-pins in the same ADR 0011 wave. v0.10.0 (Spec ADR 0008): plane histograms schema 6,
        # plane_histograms.parquet and its content_sha256; the tag preprocessing
        # v0.10.0 pins. Pin set P: the tagged v0.12.1 release commit 5587318 (full commit),
        # the one preprocessing 30a58a1 pins; it may be replaced by the tag v0.12.1.
        "morphobricks-normalization @ git+https://github.com/CellMigrationLab/"
        "morphobricks-normalization.git@558731826aa9f887921547f30e0ec6295fafc9e3",
        # plane_histograms.parquet (Spec ADR 0008 PQ8): the floor normalization requires, stated
        # explicitly as every brick that reads the plane histograms does; no upper bound.
        "pyarrow>=18",
    ],
    extras_require={
        "test": [
            "pytest",
            # tests/test_otsu_against_skimage.py compares the Otsu threshold with scikit-image's
            # (test only: the package never imports it).
            "scikit-image",
            # tools/gates/equivalence.py (the vendored ADR 0014 gate tool) imports pandas;
            # tests/test_routes_demo_image.py runs it.
            "pandas",
            # tests/test_installers.py pip-installs the installer's layouts (a venv made
            # without pip, such as uv's, has none).
            "pip",
            # tests/test_installers.py runs the release script .tools/python/bump_constructor.py
            # (the installer's file list), which reads construct.yaml with PyYAML.
            "pyyaml",
            # tools/check.py and tests/test_code_rules.py: the code standards (design v0.4
            # §9). Pinned, because the baseline of existing findings is Ruff's at this version.
            "ruff==0.17.3",
            # tests/test_notebook_file.py runs the notebook in a local kernel (with the
            # notebook extra; skipped without it).
            "nbclient",
            "nbformat",
            "ipykernel",
        ],
        "notebook": [
            "ipywidgets",
            "matplotlib",
            "pillow",
            "tqdm",
            "joblib",
            "jl-hidecode",
        ],
        "torch": [
            "torch",
        ],
        # OME-Zarr images and OME-NGFF label masks: the preprocessing brick's
        # zarr reader, at the same tag as the core dependency above. The former
        # name of this extra, ``preprocessing``, is gone: the preprocessing brick
        # is a core dependency.
        "zarr": [
            "morphobricks-preprocessing[zarr] @ git+https://github.com/CellMigrationLab/"
            "morphobricks-preprocessing@30a58a105540a3d6ffb97d768e1302532cb99c95",
        ],
    },
)
