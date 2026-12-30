# Shared Task 2: Reproducibility and API Audit

## Scope and submitted artifact

This package documents the locally selected Task 2 artifact task2_24dec17_13.zip, containing 7,031 predictions. Confirmation against the participant's last Codabench upload is required. Prediction SHA-256: e868b3d9eb3657e4feda57bfd8f7537640f06e26980306fdf0702a683303b280. Preparing this package did not generate, alter, tune, or replace test predictions.

## Method and data processing

The final detector is an LLM classifier using a frozen, automatically optimized prompt. It is not a hybrid neural ensemble and uses no confidence threshold or fallback. The official Task 2 training set contains 20,000 human/generated pairs; repeated human texts are deduplicated by normalized text and label. Groups sharing normalized text are linked, yielding 24,000 examples grouped by source components. Grouped outer and inner splits use seeds 42 and 43. No test example is used in fitting, prompt optimization, adaptation or augmentation.

## Prompt optimization and selection

A stratified sample of 192 inner-training texts supplies feedback; 768 inner-development texts select the prompt; 768 outer-held-out texts evaluate the frozen winner. Sampling uses seeds 3207, 3208 and 3209, with equal counts per language and label. Two optimizer rounds propose three candidate instruction strategies each. Up to 24 labelled official training examples are supplied to each optimizer call. Selection maximizes development macro-F1; ties retain the incumbent. The winner, round2-candidate3, was frozen at 2026-12-24T16:43:03.191187+00:00. Every optimizer example is verified against the feedback partition. The selected prompt achieved 0.996094 selection macro-F1 and 0.992187 held-out macro-F1. The generic prompt achieved 0.988281 on the same holdout; the outer-trained SVM comparator achieved 0.976552. These are training-derived comparisons, not official test scores. There is no threshold-selection process in the final classifier.

## LLM inference configuration

The detector uses an LLM through a configurable chat-completions API. The exact model identifier, reasoning setting, client dependency and generation arguments are retained in the source code and frozen configuration files. Optimizer and classification requests use the recorded settings consistently. Up to 32 independent requests run concurrently; the classifier initially waits 60 seconds and the optimizer 180 seconds. SDK retries are disabled. The original provider identity and endpoint-specific execution configuration are preserved in the encrypted organizer-audit.zip.gpg archive included in the repository. Its passphrase must be supplied privately to the organizers; see ORGANIZER_ACCESS.md. These details are required by the organizers and must also be supplied; this public companion does not constitute complete provider disclosure. The model is proprietary, and API compatibility does not imply open model weights.

## Test execution and retries

Every test request uses exactly one official passage plus the frozen system prompt, without other test passages, source identifiers, tools, web search or retrieval. There are 7,035 test request events: 7,031 successful responses and four recorded timeout failures. The four missing records succeeded under a 180-second client timeout with unchanged generation arguments. All 7,031 final labels match the corresponding raw response. Successful test usage totals 7,284,150 tokens, including 5,143,720 prompt and 2,140,430 completion tokens; completion includes 2,060,861 reasoning tokens. Failed-call usage not returned by the provider is not inferred.

## Evidence of the data boundary

The full verifier checks official dataset SHA-256 hashes; regenerated training record ordering and group partitions; every evaluation request against its official training record; both optimizer requests against the fitting subset; all test requests against one official test record; and every final label against the raw response. Only model, messages and reasoning_effort are allowed request keys. Original API responses, including any returned metadata, are retained unchanged. This provides evidence that no external task data or retrieval/tool inputs were supplied by the client. It cannot independently inspect the provider's internal implementation or pretraining.

## Reproduction and review

The README gives setup, verification, original-response replay and optional fresh API inference commands. The standard-library replay reproduces prediction.json byte-for-byte without credentials. Full verification checks all 11 training-derived evaluations and the final test run after downloading official data and rebuilding grouped training records. The raw API request/response logs are preserved byte-for-byte in this public companion. Provider-neutral source adaptations and endpoint omissions in companion metadata are explicitly documented. Original source snapshots and provider-specific records are included in the encrypted organizer-only archive. The public verifier checks the available request/input/label evidence and explicitly excludes the omitted provider disclosure. Fresh API calls may differ because the proprietary service is stochastic and model aliases can change.

## Sharing and limitations

The package contains full official passages inside request logs and is prepared for organizer access for this competition audit. It should not be treated as an unrestricted dataset release. The final Codabench upload must be confirmed by the participant. The displayed submission check of 1 is not macro-F1; no official test macro-F1 is claimed here. The original data and execution records remain preserved, and no new test-driven tuning was performed.
