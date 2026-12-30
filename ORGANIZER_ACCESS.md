# Organizer access to complete original evidence

Download [organizer-audit.zip](organizer-audit.zip). It opens normally without a
password and contains the complete original provider details, source snapshots,
execution records and API request/response logs. No API credentials are included.
Provider/model settings are also directly available in
[evidence/provider-disclosure.json](evidence/provider-disclosure.json).

```bash
python3 -m zipfile -e organizer-audit.zip organizer-review
cd organizer-review
python3 verify_package.py
python3 replay_predictions.py
```

Original archive SHA-256:
`ba0ed6469ad6fcaf2a0aaa43509813946f6e2a088904fa33ad9603eb65689bc4`

The ZIP is byte-identical to the preserved organizer-review package. Its README
contains the full input, group-split and API-log verification commands. The public
scripts are portability adaptations; the original source and configuration are
preserved unchanged in the archive.

The participant should confirm that `task2_24dec17_13.zip` was the final uploaded
artifact and include the registered team name in the email subject.
