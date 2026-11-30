# Claims of the reduced draft

Approved by Jack on 2026-11-30. `embedding_reduced.tex` asserts these and nothing stronger. An audit checks the draft against this list. A conclusion changes only when one of these claims is shown false, not when a number moves inside its stated range.

## Claims

### The code (section 1)

1. A code of M random plane waves has a dot product that equals, on average, a Gaussian function of distance, with half-width 1.18 r. Proved.
2. M does not move the half-width. It sets fluctuations of size 1/sqrt(2M) about the Gaussian. Proved and simulated.
3. The grid code and the sparse hippocampal layer of the grid and place circuit do not have such a kernel. Simulated, for this model's populations.

### Rotation and threshold (section 2)

4. A rotation leaves every dot product unchanged. Exact.
5. Each rotated unit is a Gaussian random function whose covariance is the population kernel, so it is one cell of the model of Mainali et al. with correlation length r. Proved, and checked in simulation in Appendix A.
6. After a threshold, with the mean rate removed, similarity still falls with distance and is narrower. Its half-width is c(theta) r, with c from 1.05 to 0.62, independent of M and of the number of units. Proved and simulated.
7. Field size, field count and spacing follow from r and theta by the stated formulas, for thresholds where fields are separate. Proved, simulated within 7%.
8. The code has two free settings, half-width and threshold. Field size stays within a factor of two of the kernel's full width, and the threshold sets how many fields there are. Derived and simulated.

### From grid cells (section 4 and the bound in section 3.2)

9. No linear readout of a periodic grid code has a wavelength longer than the largest grid period. Proved.
10. A random projection of grid cells with phase-blind weights and its mean removed has a correlation length of at most 0.195 of the largest grid spacing. Its mean field is then at most 0.61 spacings at 50% active and 0.28 at 10%. Proved under those conditions.
11. Products of module phases give waves of any wavelength, and a three-stage network computes the code from the grid code. Proved for coprime integer periods, simulated to 2e-9.

### Recordings (section 3)

12. In CA3 on one 18 m track, fields are 1.7 to 2.4 measured half-widths long, inside the code's range of 1.5 to 3.0. One study, three levels.
13. On that track, intermediate and ventral CA3 stay correlated over about 8 and 10 times the distance that entorhinal cells do at the matching level. So those CA3 kernels are not a thresholded random projection of the recorded entorhinal cells. Two studies from one laboratory; needs no model.
14. Dorsal half-widths are a small share of large environments, at most about 0.15 E in arenas and 0.04 E on tracks of 16 m and more. Ventral CA3 has the largest share measured, 0.2 E. Mixed sources, robust to a factor of two. The fall of the share with environment size sits against claim 18 and is stated in the draft as an open problem.
15. In one arena, fitting r and theta to single-cell field statistics gives the scale of the population correlation to within about 30% and does not give its shape. The fit depends on smoothing. Our analysis, four rats.
16. Recorded cells differ from one another more than one threshold allows. The variance of field count is twice the model's in the rat arena and six times in bats. Our analysis.
17. On single-cell statistics the code's units cannot be told from independent Gaussian-process cells, and none of our data tests separates the two. Simulated, and our analysis.

### The argument

18. A memory that compares places by dot product needs similarity that tracks distance, and the half-width is a functional choice. In our agent a half-width of E/4 is enough. Pending the navigation result.
19. If place fields arise by random projection and threshold, and grid cells drive place coding, then kernels like those of intermediate and ventral CA3 need a population with slower correlations than the grid code between the two. The phase-product network is one such map. Conditional on both premises.

## Not claimed

- Any fixed half-width as a premise.
- That dorsal CA1 or dorsal CA3 exceed what a direct grid readout allows. These are given as ranges with no verdict.
- That 3.7 m, or any value, is the largest grid spacing.
- A single value for the length reported by Mainali et al. Both readings are shown (r equal to it, and sqrt(2) times it).
- That fields predict the kernel to better than a factor of about 1.5.
- That any test here supports our shared-kernel population over independent cells.
- That the code matches a particular recorded population.
- A general bound on the width of a grid readout's kernel. Only the correlation-length bound of claim 10 is proved.
- How the navigation requirement depends on the number of units.

## Soft inputs behind section 3

- Only Mainali et al. (2025) and Kjelstrup et al. (2008) have been checked against the papers themselves. Brun, Stensola, Harland, Eliav, Rich, Mao, Resnik and Tanni rest on the literature notes, some of them figure readings.
- The fitted r moves by a factor of 1.7 with the smoothing of rate maps.
- The reading of the Mainali length is unconfirmed by its authors.
