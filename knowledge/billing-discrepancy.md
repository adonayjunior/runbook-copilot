# Billing discrepancy triage

Capture the invoice reference, charge code, service date and expected amount. Compare the source event with the pricing rule version active on the service date. Never edit the original transaction to force a match.

Classify the discrepancy as missing event, duplicated event, pricing-rule mismatch or manual adjustment. For a duplicated event, suspend downstream posting and send the identifiers to revenue assurance. For a pricing mismatch, request rule-owner validation before recalculation.

Resolution evidence must include the classification, approved action, before-and-after values and reviewer identity.
