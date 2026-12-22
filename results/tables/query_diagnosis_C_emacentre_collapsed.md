Cosine similarity of MFAM query embeddings (C_consistency, 16 CASIAv1 images; heavy = ×0.5 + JPEG QF50). Raw queries of different images are more alike than two views of one image, so a raw cosine loss carries almost no signal; after centring, the image-specific parts of the two views agree only weakly.

| level   |   dim |   raw: same image clean vs heavy |   raw: different images |   centred: same image clean vs heavy |   centred: different images |   centred/raw norm |
|:--------|------:|---------------------------------:|------------------------:|-------------------------------------:|----------------------------:|-------------------:|
| Q1      |    64 |                           1.0000 |                  1.0000 |                               0.5623 |                     -0.0626 |             0.0026 |
| Q2      |   128 |                           1.0000 |                  1.0000 |                               0.2400 |                     -0.0618 |             0.0021 |
| Q3      |   320 |                           1.0000 |                  0.9999 |                               0.1963 |                     -0.0541 |             0.0075 |
| Q4      |   512 |                           1.0000 |                  0.9999 |                               0.1622 |                      0.1347 |             0.0055 |
