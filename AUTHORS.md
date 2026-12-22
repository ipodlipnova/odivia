# Authors and software provenance

## Odivia

**Irina V. Podlipnova** is the author and maintainer of Odivia. She leads the research project and its development. The library brings together work on discrete choice, transport equilibrium, sparse optimization and OD estimation. The [research references](CREDITS.md) name the coauthors of the underlying methods.

## Original software

**Ilya Zabara** created [pytraffic](https://github.com/zabara-id/pytraffic) and holds the copyright in its [MIT notice](LICENSE). His contributions include the [network graph](https://github.com/zabara-id/pytraffic/commit/64d6d1ef4be04a52dc0385efe59d921dd8b58c9c) and [experiment implementation](https://github.com/zabara-id/pytraffic/commit/b352547af83767eb3efec69c6aa8d20169f76a92).

**Abrackadabrr** contributed to the upstream [Beckmann solver](https://github.com/zabara-id/pytraffic/commit/beb2a004f30ae8721fdbe2cda443dd1793e69da7) and [gradient calculations](https://github.com/zabara-id/pytraffic/commit/1cff0d1443f1a6a7f4fa43e65f2e6bf6c7348c18). The name follows the public commit history. An [earlier commit](https://github.com/zabara-id/pytraffic/commit/2d0a557ec64949f01718232f0c07128b7a9532ed) mentions an initial Beckmann implementation from a previous repository. The commit and its two added files give no repository name or URL.

Odivia started from [pytraffic revision ed65632](https://github.com/zabara-id/pytraffic/tree/ed656322d4117feeec6def32d7e0d17cafa8d048). See the [original history](https://github.com/zabara-id/pytraffic/commits/ed656322d4117feeec6def32d7e0d17cafa8d048/) for the upstream record. Odivia maintains its own history. The [migration guide](docs/migration.md) describes the changes to initialization, convergence checks, sensitivity and the public API.

## Data

The optional Sioux Falls experiment uses the [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) repository, maintained by the Transportation Networks for Research Core Team. The dataset is downloaded separately. See [data credits and terms](CREDITS.md#data).
