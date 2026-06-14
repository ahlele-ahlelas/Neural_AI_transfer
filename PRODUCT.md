# Product

## Register

product

## Users
Hobbyist artists, students, and ML-curious people who want to repaint a photo in the style of another image. They arrive with two pictures (a content photo and a style/artwork) and want a stylized result they can download. Context: a focused creative session, often at night, frequently on a phone or laptop. Most have no ML setup; a few will run the companion Colab notebook for maximum quality.

## Product Purpose
A deployable web front-end for neural style transfer. It runs two engines: an instant in-browser engine (TensorFlow.js arbitrary stylization) that works with zero setup on any static host, and an optional high-quality engine served from the user's Colab notebook (PyTorch optimization NST) reached over a public tunnel URL. Success = a first-time visitor produces and downloads a good stylized image within a minute, with no install.

## Brand Personality
Studio, precise, quietly confident. Feels like a darkroom / editing tool, not a toy and not a SaaS dashboard. Voice is plain and instructional. The artwork is the hero; the UI recedes.

## Anti-references
- Generic SaaS landing pages with hero-metric templates and tiny tracked eyebrows.
- The neon-purple/blue "AI art tool" gradient cliche.
- Glassmorphism-everywhere dribbble mockups.
- Identical icon+heading+text card grids.

## Design Principles
- The image is the subject; chrome stays out of its way.
- Show state honestly: model loading, stylizing progress, errors, and which engine ran.
- Zero-setup first: the deployed site must do something useful before any Colab is connected.
- Direct manipulation: drag, drop, slide, compare. No buried menus.

## Accessibility & Inclusion
WCAG 2.1 AA: body text >= 4.5:1, controls keyboard-operable with visible focus, `prefers-reduced-motion` honored, all interactive controls labeled for screen readers.
