# Release checklist

- Build the native libraries and test probes using the [build guide](build.md).
- Run `python -m pytest` against the prebuilt artifacts. Runtime compilation must remain disabled.
- Check the distribution contents and run the installed-wheel tests outside the checkout.
- Verify the sandwich cases before Franka acceptance. Record the model, initial state, solver settings and loaded binaries in a fresh directory for each run. Follow the [contact protocol](../experiments/contact/README.md).
- Report physical validation separately from unit tests and GPU throughput.
