# Procurement and Vendor Security Memo

This memo records the security requirements Northwind applies to suppliers that process company or customer data. It is a synthetic policy for the portfolio demo.

## Required attestations

Tier 1 suppliers must provide a current SOC 2 Type II report and ISO 27001 certification. A penetration test from an independent firm is required every 12 months. Suppliers must maintain an inventory of subprocessors and give 30 days' notice before adding a new subprocessor that handles Northwind data.

Northwind reserves the right to audit a Tier 1 supplier with 14 days' notice. Audits may be conducted remotely or on site. Suppliers must enforce multi-factor authentication for all administrative access.

## Vulnerability management

Critical vulnerabilities must be remediated within 14 days. High severity vulnerabilities must be remediated within 30 days, and medium severity within 90 days. Suppliers must provide a software bill of materials for any custom software delivered to Northwind. A confirmed security incident affecting Northwind data must be reported within 24 hours.

## Contract requirements

Contracts must include confidentiality, data-return and deletion clauses. Suppliers may not use Northwind customer data to train external models without written approval. Insurance requirements are reviewed annually by the procurement team.
