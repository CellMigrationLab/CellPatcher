- A preprocessing run refused when it is opened keeps preprocessing's own code and message for every
  refusal that has a code, for example `masks_folder_not_found` or `manifest_section_digest_mismatch`
  (issue #144). Before, all but the `RUN_FOLDER_*` codes, `A_DESCRIPTION_REQUIRED` and `A_DRAFT_REFUSED`
  became `preprocessing_run_refused`, with advice to run preprocessing again. `preprocessing_run_refused`
  stays for a refusal without a code, and `zarr_extra_missing` for a missing zarr package.
