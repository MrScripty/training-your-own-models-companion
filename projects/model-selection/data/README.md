# Customer request corpus

These English messages were invented for this project and are distributed under the [repository license](../../../LICENSE). They contain no real customer records. Each row represents one fictional customer with a request and a follow-up. Both have the same destination. A refund changes a payment, an invoice supplies a document, delivery concerns a shipment and access concerns entry to an account.

There are 16 customers per destination. Within each destination, sort by SHA-256 of the UTF-8 string `seed:customer` and allocate whole customers in train, validation, test order. The [configuration](../configs/split.json) gives 9, 3 and 4 customers per class, or 72, 24 and 32 messages overall. The manifest records counts and file hashes. Use customer IDs for grouping only. Both IDs and source row order reveal label information.

The messages are short, balanced and written together. The holdout is public and reproducible. Its separation depends on the evaluation procedure. A comparison here cannot establish performance on real customers or languages. For a deployment decision, collect a new independently labeled sample with representative frequencies and ambiguous cases.
