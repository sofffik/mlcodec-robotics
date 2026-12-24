# Security

Please do not describe a vulnerability in public. Open an issue that only says that you found a security problem and in which part; you will get a private way to send the details. Fixes go into the latest version.

What to know before opening a file:

- Reading a packed folder runs no code from it, and `unpack` refuses names that lead out of the target folder.
- Checksums find damage and mistakes. They do **not** protect from someone who changes a file on purpose. The decoders are written in C and were tested with random damage, not audited: do not open files from sources that you do not trust.
- A packed dataset contains everything that the dataset contains, camera pictures included. Features are made from the pictures and may reveal them in part. Share both only as you would share the dataset.
