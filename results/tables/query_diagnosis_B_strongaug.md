Cosine similarity of MFAM query embeddings (B_strongaug, 16 CASIAv1 images; heavy = ×0.5 + JPEG QF50). Raw queries of different images are more alike than two views of one image, so a raw cosine loss carries almost no signal; after centring, the image-specific parts of the two views agree only weakly.

| level   |   dim |   raw: same image clean vs heavy |   raw: different images |   centred: same image clean vs heavy |   centred: different images |   centred/raw norm |
|:--------|------:|---------------------------------:|------------------------:|-------------------------------------:|----------------------------:|-------------------:|
| Q1      |    64 |                           0.9432 |                  0.9676 |                               0.2059 |                     -0.0362 |             0.1485 |
| Q2      |   128 |                           0.9527 |                  0.9742 |                               0.1926 |                     -0.0289 |             0.1304 |
| Q3      |   320 |                           0.9805 |                  0.9912 |                               0.1623 |                     -0.0281 |             0.0785 |
| Q4      |   512 |                           0.9990 |                  0.9997 |                               0.1779 |                     -0.0468 |             0.0156 |
