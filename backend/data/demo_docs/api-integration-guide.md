# Atlas Telemetry API Integration Guide

The Atlas Telemetry API lets customers send inspection readings and receive fleet events. This guide covers authentication, limits and reliable delivery.

## Base URL and authentication

The production base URL is https://api.northwind-robotics.example/v2. Clients authenticate with OAuth 2.0 client credentials. An access token is valid for 3600 seconds. Requests without a valid bearer token receive HTTP 401. The `telemetry:write` scope is required to submit readings and `fleet:read` is required to query fleet status.

## Rate limits and telemetry endpoint

The rate limit is 600 requests per minute per tenant. When the limit is exceeded the API returns HTTP 429 with a `Retry-After` header. The main ingestion endpoint is `POST /v2/telemetry`. A batch may contain at most 500 readings. Clients should send an `Idempotency-Key` header so retries do not create duplicate readings.

Each reading requires a device identifier, UTC timestamp, temperature in Celsius, and a confidence value between 0 and 1. Timestamps older than 30 days are rejected with HTTP 422.

## Webhooks and availability

Webhook payloads are signed with HMAC-SHA256 using the tenant secret. The signature is sent in the `X-Northwind-Signature` header. Consumers should verify the signature before processing. The API service-level objective is 99.9 percent monthly availability, excluding announced maintenance. Breaking changes are announced at least 90 days in advance.
