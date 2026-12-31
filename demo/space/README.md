---
title: Camber
emoji: 🪽
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Foil sections from performance goals, checked
---

# Camber

Say how a wing, hydrofoil or rudder must perform. Camber finds a section, checks it in NeuralFoil, and gives you a `.dat`
file for XFLR5, XFoil or CAD, and an outline at real size.

Every check is a simulation. No Camber section has been tested in air or water. Camber works on 2D sections only and does
not check strength or ventilation. Do not let people depend on a section that you have not tested.
