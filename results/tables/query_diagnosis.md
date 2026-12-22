Cosine similarity of MFAM query embeddings (A_baseline, 16 CASIAv1 images; heavy = ×0.5 + JPEG QF50). Raw queries of different images are more alike than two views of one image, so a raw cosine loss carries almost no signal; after centring, the image-specific parts of the two views agree only weakly.

| level   |   dim |   raw: same image clean vs heavy |   raw: different images |   centred: same image clean vs heavy |   centred: different images |   centred/raw norm |
|:--------|------:|---------------------------------:|------------------------:|-------------------------------------:|----------------------------:|-------------------:|
| Q1      |    64 |                           0.9480 |                  0.9630 |                               0.2163 |                     -0.0356 |             0.1573 |
| Q2      |   128 |                           0.9635 |                  0.9746 |                               0.1955 |                     -0.0292 |             0.1290 |
| Q3      |   320 |                           0.9883 |                  0.9939 |                               0.1295 |                     -0.0234 |             0.0639 |
| Q4      |   512 |                           0.9995 |                  0.9997 |                               0.1763 |                     -0.0513 |             0.0162 |
