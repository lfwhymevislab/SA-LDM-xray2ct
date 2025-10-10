# 🧠 SA-LDM: Spatial Attribute–aware Latent Diffusion for 3D CT Reconstruction from Biplanar X-rays

This repository presents **SA-LDM**, a _Spatial Attribute–aware Latent Diffusion Model_ designed to reconstruct high-fidelity 3D CT volumes from only biplanar (orthogonal) X-ray projections.  
By explicitly incorporating **structured geometric priors** into the latent diffusion process, SA-LDM achieves superior spatial consistency and anatomical fidelity across diverse anatomical regions.

---

## 🎬 Demo of Generated Results

<table align="center">
<tr>
<td align="center">
<b>CT Reconstruction (Pelvic Dataset)</b><br>
<img src="assets/gifs/compress_ct_rec_pel.gif" width="320">
</td>
<td align="center">
<b>CT Reconstruction (Lung Dataset)</b><br>
<img src="assets/gifs/compress_ct_rec_lidc.gif" width="320">
</td>
<td align="center">
<b>Segmentation from Reconstructed CT (Pelvic)</b><br>
<img src="assets/gifs/compress_ct_rec_pel_seg.gif" width="320">
</td>
</tr>
</table>

## 📦 Supplementary Materials

For more detailed visualizations and supplementary experiments, please download our high-resolution `.mp4` materials below:

🔗 [**Download Supplementary Material (demo.mp4)**](https://github.com/lfwhymevislab/SA-LDM-xray2ct/tree/main/assets/videos/demo.mp4)

## 🗺️ Open-Sourcing Plan

We will progressively open-source different components of **SA-LDM**.  
Each phase will be released sequentially once the corresponding materials are finalized.

- [✅] **Phase 1: Reconstruction Demos & Supplementary Materials**  
  Publish representative 3D CT reconstruction demos and the supplementary materials accompanying our paper.  
  These include high-resolution `.mp4` visualizations of reconstruction and segmentation results.

- [ ] **Phase 2: Data Preprocessing & Geometry Configurations**  
  Release data preprocessing pipelines, YAML-based imaging geometry configurations, and data conversion scripts.

- [ ] **Phase 3: Full Training Framework**  
  Provide the complete training code, experiment configurations, and reproducibility scripts for SA-LDM.

---

## 📘 Release Policy

The complete implementation of **SA-LDM**, including training code and pretrained models,  
will be released after the paper is accepted.
