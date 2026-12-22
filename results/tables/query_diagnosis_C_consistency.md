Cosine similarity of MFAM query embeddings (C_consistency, 16 CASIAv1 images; heavy = ×0.5 + JPEG QF50). Raw queries of different images are more alike than two views of one image, so a raw cosine loss carries almost no signal; after centring, the image-specific parts of the two views agree only weakly.

| level   |   dim |   raw: same image clean vs heavy |   raw: different images |   centred: same image clean vs heavy |   centred: different images |   centred/raw norm |
|:--------|------:|---------------------------------:|------------------------:|-------------------------------------:|----------------------------:|-------------------:|
| Q1      |    64 |                           0.9998 |                  0.9978 |                               0.9069 |                     -0.0577 |             0.0422 |
| Q2      |   128 |                           0.9983 |                  0.9908 |                               0.7693 |                     -0.0583 |             0.0844 |
| Q3      |   320 |                           0.9992 |                  0.9928 |                               0.9348 |                     -0.0176 |             0.0659 |
| Q4      |   512 |                           0.9991 |                  0.9942 |                               0.7630 |                     -0.0528 |             0.0595 |
