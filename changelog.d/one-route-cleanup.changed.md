- Internal clean-up, no result, refusal, default or file format changes: the four patch modes share one loop in
  `run_patching`, the CSV tables one writer, a run's masks and object sets one stacking of planes, and the steps
  that only passed a value on are gone.
