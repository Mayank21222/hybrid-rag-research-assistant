# Firmware 4.2.1 Release Notes

Firmware 4.2.1 was released on 14 September 2026 for the TS-999 Thermal Scanner. It is a security and reliability release.

## Security fixes

Firmware 4.2.1 patches CVE-2026-1187, a vulnerability in the local diagnostics service that could allow an unauthenticated user on the same network segment to read cached images. There is no evidence of exploitation in customer environments. The release also enables TLS 1.3 for all outbound connections and rotates the device onboarding certificate.

## Reliability and performance

The battery runtime estimate improved by 7 percent through a revised sleep scheduling algorithm. Thermal calibration now completes 20 percent faster. The release fixes a rare display freeze that occurred when the device switched between Wi-Fi networks. Minimum bootloader version is 3.1; devices on older bootloaders must be updated by an authorized service centre.

## Rollout and rollback

The rollout is staged at 10 percent, 50 percent and 100 percent of the fleet, with a 48-hour observation period between stages. The rollback window is 72 hours after installation. The firmware package checksum is published as a SHA-256 digest in the support portal. Customers must not install firmware from unofficial mirrors.
