- The tool that writes the installers' lock files is `uv` 0.13.4 instead of 0.13.3, which trusts a certificate authority
  whose keys were stolen (GHSA-hq85-5cpj-mr62). No lock file was written with the old version.
