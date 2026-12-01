# Research data and attribution

The motion files under `data/{gz,dg,long360}/motion.jsonl.gz` are adaptations of **VRU Basketball** from AVS-VRU, distributed by BestWJH under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). We distribute these motion adaptations, the camera configurations, and the original measurements, figures, and documentation in this repository under the same license. Credit the source dataset and this MPSVV release and describe modifications when redistributing them.

- [VRU Basketball dataset card and source revision](https://huggingface.co/datasets/BestWJH/VRU_Basketball/tree/8592b0ddd27938e2c12dbd592fca2ecca54dec38).
- Jiahao Wu, Rui Peng, Jianbo Jiao, Jiayu Yang, Luyang Tang, Kaiqiang Xiong, Jie Liang, Jinbo Yan, and Ronggang Wang. *LocalDyGS: Multi-view Global Dynamic Scene Modeling via Adaptive Local Implicit Feature Decoupling*. ICCV, 2025. [Authors' project](https://github.com/WuJH2001/LocalDyGS).
- Jiahao Wu, Rui Peng, Zhiyan Wang, Lu Xiao, Luyang Tang, Jinbo Yan, Kaiqiang Xiong, and Ronggang Wang. *Swift4D: Adaptive Divide-and-Conquer Gaussian Splatting for Compact and Efficient Reconstruction of Dynamic Scene*. ICLR, 2025. [Paper](https://openreview.net/forum?id=c1RhJVTPwT).
- Adaptations include selecting player tracks, estimating multiview joints and ball centers, filling bounded temporal gaps with recorded provenance, fitting human joint chains, and transforming locations into a shared metric court frame. The GZ display motion uses temporally smoothed joint animation.
