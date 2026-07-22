# Third-party models and software

This repository contains integration code only. It does not grant rights to redistribute or
use third-party models, weights, datasets, or container images.

## MANO

MANO is owned by the Max Planck Society and is licensed separately for approved uses. Users
must register, accept the official license, and download the model themselves:

- Website: https://mano.is.tue.mpg.de/
- License: https://mano.is.tue.mpg.de/license.html

Do not commit `assets/mano/models/*.pkl` to this repository.

## SAM 3, HaMeR, S2M2, and Ego SLAM

SAM 3 weights, HaMeR, S2M2, and the Ego SLAM Docker image are external dependencies. Obtain
them from their respective official distributions and comply with their licenses and terms.
They are intentionally excluded from the GitHub release folder.

## Data and checkpoints

Raw MCAP recordings, extracted images, depth maps, trajectories, event artifacts, and trained
checkpoints are not part of the source release. Before sharing any derived data or checkpoint,
verify participant consent, privacy requirements, dataset terms, and third-party model terms.
