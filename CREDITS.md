# Project origins and credit

Irina V. Podlipnova develops and maintains Odivia. It grew out of [pytraffic](https://github.com/zabara-id/pytraffic), originally written by **Ilya Zabara** with subsequent contributions by other developers. The reference revision is [ed65632](https://github.com/zabara-id/pytraffic/tree/ed656322d4117feeec6def32d7e0d17cafa8d048). Its [MIT license and copyright notice](LICENSE) are retained verbatim. See the [upstream history](https://github.com/zabara-id/pytraffic/commits/main/src/) for individual contributions, including those under the account Abrackadabrr.

Pytraffic supplied the starting point for the network representation, Beckmann assignment and origin–destination recovery experiments. Odivia has a separate API, a sparse equilibrium sensitivity system, hierarchical choice and scheduling models, a block optimization solver and additional numerical studies. The [migration guide](docs/migration.md) describes the computational differences. This repository does not include historical commit objects from pytraffic.

See [Authors and software provenance](AUTHORS.md) for individual upstream contributions and the earlier solver history.

## Research

- Irina V. Podlipnova. *Hierarchical Population Loading Games and Discrete Choice Models*. MIPT, 2026. [Dissertation materials](https://mipt.ru/institute/departments/dissertatio/soiskateli/fm/podlipnova-irina-vyacheslavovna).
- E. V. Gasnikova, A. V. Gasnikov, D. V. Yarmoshik, M. B. Kubentaeva, M. I. Persianov, I. V. Podlipnova, E. V. Kotlyarova, I. A. Sklonin, E. D. Podobnaya and V. V. Matyukhin. [Multistage Transportation Model and Sufficient Conditions for Its Potentiality](https://doi.org/10.1134/S1064562423600860), 2023.
- I. V. Podlipnova, M. I. Persiianov, V. I. Shvetsov and E. V. Gasnikova. [Transport modeling: averaging price matrices](https://doi.org/10.20537/2076-7633-2023-15-2-317-327), 2023.
- I. V. Podlipnova, Y. V. Dorn and I. A. Sklonin. [Cloud interpretation of the entropy model for calculating the trip matrix](https://doi.org/10.20537/2076-7633-2024-16-1-89-103), 2024.
- V. Guseva, I. Sklonin, I. Podlipnova, D. Yarmoshik and A. Gasnikov. [An Equilibrium Dynamic Traffic Assignment Model with Linear Programming Formulation](https://doi.org/10.1007/978-3-031-79119-2_2), 2025.
- Irina V. Podlipnova, Evgenii A. Ilin, Ilya D. Zabara, Demyan V. Yarmoshik and Evgenia V. Gasnikova. [*Origin–destination matrix recovery from partially observed equilibrium link flows*](https://github.com/zabara-id/pytraffic/blob/ed656322d4117feeec6def32d7e0d17cafa8d048/article/main.tex). Joint research on the inverse problem.
- I. V. Podlipnova, M. K. Mashtaler, A. D. Agafonov, Y. V. Dorn and A. V. Gasnikov. *Smooth or separable? Sparse block acceleration for entropy-regularized linear programs*, [arXiv:2609.32558](https://arxiv.org/abs/2609.32558). The implementation here follows the fixed schedule of Algorithm 1 in the dissertation. The original paper's experiment code is separate.

When reporting results, cite the software version, the relevant research and any data used.

## Data

The optional Sioux Falls example reads files maintained by the Transportation Networks for Research Core Team. See [the dataset](https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls) and [the source terms and requested attribution](https://github.com/bstabler/TransportationNetworks#license). No third-party network or trip files are distributed in this release.
