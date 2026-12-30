# Organizer access to complete original evidence

The public code and report use provider-neutral terminology. The actual original
provider identity, endpoint-specific execution configurations, unmodified source
snapshots, console logs and complete request/response records are preserved in
`organizer-audit.zip.gpg`. This is the original organizer-review ZIP encrypted
as a single file, not a rewritten or substituted audit.

The participant must send the passphrase privately to the organizer alongside
the repository link. Merely publishing this encrypted file does not establish
that the organizer has access; access remains pending until the passphrase is delivered.
No service API token or credential is included in either package.

## Open the original archive

Install GnuPG if needed, then run from the repository root:

```bash
gpg --output organizer-audit.zip --decrypt organizer-audit.zip.gpg
python3 -m zipfile -e organizer-audit.zip organizer-review
cd organizer-review
python3 verify_package.py
python3 replay_predictions.py
```

GnuPG prompts for the passphrase. Do not put it in command arguments, GitHub
issues, source files or shell history. The decrypted ZIP SHA-256 must be:

`ba0ed6469ad6fcaf2a0aaa43509813946f6e2a088904fa33ad9603eb65689bc4`

The original package README describes the complete provenance verifier, including
official dataset downloads and source-group reconstruction. The public code has
portability adaptations; the encrypted source snapshots and original records
are preserved byte-for-byte. See its original source and package manifests.

The participant must also confirm that `task2_24dec17_13.zip` was their actual
last Codabench upload and supply the registered team name in the email subject.
