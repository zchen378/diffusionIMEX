"""Regression checks for the 1D learned-dissipation-operator prototype.

    python learned_dissipation/experiments/verify_prototype.py      # about 11 min (check 9: about 2.5 min)

1. The LDO path with the host dose (no host fix) is bit-identical to the upstream host; so is it with the new keys
   s2=0 and dump= (no dispersion term; writing the dump changes nothing).
2. Every face's effective level stays inside the exact band [nu^2, 1] (round-off tolerance), and the effective pair
   (mu_eff, s2_eff) inside the exact joint admissible set (bands1::band_1d, header slot 19 viol_joint < 1e-14).
3. After FCT limiting, every cell's density stays inside its local bounds (round-off tolerance).
4. With the host fix (conservative energy, preconditioned warm-started GMRES, 3 Picard iterations), mass, momentum and energy
   are conserved to round-off on periodic problems, for every dose.
5. Upstream default of 2 lagged Picard iterations: at nu = 0.9, M = 1 the Lax-Friedrichs end of the band (mu = 1) is
   unstable in the coupled step (bands/FIRST_ORDER.md). Noise on a uniform M = 1 flow grows without the cap
   mu <= mu_cap_picard2_1d(nu) and decays with it (and with 3 Picard iterations).
6. Learned dose, round 1 (learned/SPEC.md, section 8):
   a. the doses without dispersion reproduce the stored experiments/results/suite_1d.json exactly (L1 of LW-FCT,
      EV-FCT and host+fix on Sod, Toro 3 and RP0, taken from the runs of checks 2-4);
   b. checks 2-4 for the dispersion channel and the network dose: constant s2 = +0.5 and -1.5 with dose=lw and with
      dose=const a=0.3, and dose=net with two random networks (learned/netio.py init_random, seeds 1 and 2, weights
      written to build/), on Sod, Toro 3 and RP0 (band, joint set, FCT bounds) and on the periodic smooth, colliding
      and blast tests (also conservation);
   c. the per-face dump of the last step (dump=): the features of an initial state (a single step of length 1e-7)
      agree with an independent numpy implementation of SPEC section 2; the dumped (a, s2) of the network dose agree
      with netio.forward and the output mapping of SPEC section 4 (also with the 2-Picard s2 range [-2, 0]); the
      constant s2 is the clamp of SPEC section 4; s2_eff = alpha s2 and alpha in [0, 1]; the level is recorded clamped;
   d. the features are mirror symmetric at stagnation (a stationary wave: face f against face N - f).
7. Coupled-step stability (SPEC section 4.1): the linearised one-step model (coupled_matrix) at the product-set corners
   inside the validated domain of every configuration with one (spectral radius <= 1 + 1e-9); the C++ one-step Fourier
   matrix (cpp_matrix: test wave with var=rho|u|p, M=) against the model and its spectral radius on the guard curve;
   outside the domain the C++ is unstable (so the domain is needed); rptwoshocks N=200 at cfl 0.9 with the host fix is
   stable with the Mach guard and unstable without it; the refused configurations exit with status 2.
8. Pressure positivity, round 2 (learned/SPEC.md, section 11; round-2 host run_suite.FIX2 = FIX + pos=1 prelax=1, the
   paper's method alone run_suite.FIX2_PAPER = FIX + pos=1):
   a. pos=0 and FIX2 write identical output files wherever the FIX2 run floors and relaxes nothing (pos_floored_solve =
      pos_floored_final = pos_relax_cells = 0; the relaxation can remove a negative internal energy before any cell
      counts as floored): host fix, LW-FCT, LW-FCT with s2 = 0.75 and dose=net (random network, seed 1) on the 10
      Riemann problems of run_suite.RIEMANN (N = 400) and smooth (N = 100, cfl 0.4); the runs that floor are listed
      (no p-floor clips, converged Newton solves, finite state);
   b. positivity cases (LW-FCT, S2MAX = LW-FCT with s2 = 0.75, net; N = 400): rptwoshocks at cfl 0.25 and 0.1, dblrare,
      rp with rho = 1, p = 0.4, u = -+3 (T = 0.15), periodic rp with rho = 1, p = 0.1, u = +-2 (T = 0.5): no p-floor clips
      (slot 15), no non-converged Newton solve, finite state, viol_joint < 1e-14, FCT bounds < 1e-12, on the periodic
      rp mass, momentum and energy conserved to 1e-13 relative (and pos=0 there: its clips create energy); the Theorem 1
      bounds pos_min_p >= theta p_eps (1 - 1e-12) and pos_margin >= -1e-12 p_eps on converged solves (gtol 1e-14,
      grestart N+8: they hold up to the linear-solve error divided by the slope M, so the run at the default gtol 1e-10
      is reported, not checked); the number of floored cells, Newton iterations (mean, max) and L1(rho) against the
      exact solution for pos=0 and pos=1; the same checks for the paper's method alone (FIX2_PAPER, default gtol);
   c. the refused configurations (pos=1 with ce=0 or closure=mk, prelax=1 without pos=1, p_eps not finite or <= 0,
      theta outside (0, 1), M0 not finite or <= 1/(gamma - 1), pnewton < 1, an unknown key, a key of test rp on another
      test) exit with status 2;
   d. the floor relaxation (FIX2) on the cases that fail without it: rp rho = 1, p = 0.4, u = -+3 at cfl 0.1 with
      S2MAX (N = 200, T = 0.11; NaN with FIX2_PAPER) completes with a finite state and max|u| <= 6 over the whole run
      (every state of a trace= file; round 1 reaches 66 at t = 0.014 and ends at 3); the periodic rp
      rho = 1, p = 0.1, u = +-5 at cfl 0.1 with LW-FCT (N = 200, T = 0.2) completes and conserves mass, momentum and
      energy to 1e-13; the LeBlanc tube (rho 1 | 1e-3, p 0.04 | 4e-11, x0 = 0.25, T = 0.9; N = 400, cfl 0.9, host dose)
      has L1(rho) <= 6e-3 against the exact solution (pos=0 and FIX2_PAPER reported); relaxed cells > 0 in each.
9. Output mapping on the exact joint set, round 2 (learned/SPEC.md, section 12; C++ only, round-2 host run_suite.FIX2):
   a. map2=1 with the random networks of 6b (seeds 1 and 2), and dose=lw s2f=c for c in {0.85, 1, 1.25, 1.45, 3}, on the
      cases of run_suite (the 10 Riemann problems at N = 400, smooth at N = 100 with cfl 0.4 and 0.95) and smooth at
      cfl = 1 (x0 within a few 1e-15 of 1 at the fastest face, where bands1::band_1d declared the band empty below the
      cap: NaN with seed 2, viol_joint = inf with s2f = 1.25, 1.45 and 3; ldo1d::band_capped is not empty): viol_joint <
      1e-14, band [nu^2, 1] < 1e-14, FCT bounds < 1e-12, finite state, no face outside the validated domain; s2f=3 is
      clamped to the cap 1.45 (1 - x0^2), so its output files are those of s2f=1.45 byte for byte;
   b. S2MAX (dose=lw s2=0.75) reproduced by dose=lw s2f=0.75 and by the corner network (map2=1, netio.init_lw with zero
      output weights and output biases (-1, 0)): on sod and smooth the final states agree to 1e-12 relative (max over
      rho, u, p of max |diff| / max |S2MAX|) with the same number of steps, on converged pressure solves (gtol 1e-14; at
      the default gtol the solver error lets the round-off difference grow to 3e-12 on smooth); the default-gtol
      differences on all 13 cases are reported (elsewhere FCT decisions at round-off can flip, e.g. on dblrare at the
      symmetry plane);
   c. frontier points, dose=lw s2f=c for c in {1, 1.45}, M in {0.1, 1, 5}, nu in {1, 0.9, 0.6, 0.3} x nu_limit(M) (at
      most 0.9999): the C++ pair (the dump of one step of the uniform state) has s2 = c (1 - x0^2) clamped to the cap,
      beyond the corner, and mu = mu_min(x0, s2) to 1e-9 (Psi(mu) = 0 and Psi(mu - 1e-9) > 0, with Psi of
      bands_first_order.hpp on a grid of S); the C++ one-step Fourier matrix (cpp_matrix at mode 15 of 32 and at the
      model's least damped mode) agrees with coupled_matrix at that pair (the tolerance of check 7), and the spectral
      radius is <= 1 + 1e-9 (the C++ matrices, and the model over 721 phi);
   d. the refused configurations exit with status 2 with the message of their rule, and run without the refused key:
      map2=1 with picard=2 (and ce=0, so that the ce=1/picard rule does not fire first); s2f with picard=2, with dose=net
      (map2=0 and 1), with dose=ev and with s2=; s2f = +-inf, nan and malformed values; map2 (dose=net and dose=lw) and
      s2f with closure=mk; map2 with dose=lw and dose=host (map2 is the network dose's mapping).
10. FCT bounds relaxed at smooth extrema, round 3 (learned/SPEC.md, section 13; fctrelax=0.25, sigma 1/2, round-2
   host): on the suite cases of check 9 (10 Riemann problems N = 400, smooth N = 100 at cfl 0.4, 0.95 and 1) and the
   periodic smooth, colliding and blast tests, with LW-FCT, S2MAX and a random map2 network: the relaxed FCT bounds
   (header slot 16), the band and the joint set, the validated domain, finite states, and conservation on the
   periodic tests; the relaxation changes the result on smooth at cfl 0.4 (LW-FCT and S2MAX: final density more than
   1e-6 from the plain run's) and gains there (S2MAX, cfl 0.4: L1 at most 0.95 of the plain bounds' run); fctrelax=0 writes the same output file as no key; with kappa = 1e-300 (cells selected, no
   bound moved) the output file is the plain run's bit for bit (sod, lax, smooth, blast; each dose); the refused
   configurations exit with status 2.
11. Round 4 (learned/SPEC.md, sections 2 and 14; C++ only): 9-input networks (resolution feature x8) and the level
   mapping map3=1 on the round-4 host (run_suite.FIX2 + fctrelax=0.25):
   a. two random 9-input networks (netio.init_random, sizes 9-32-32-2, seeds 1 and 2) with map3=1 on the cases of
      check 10: relaxed FCT bounds < 1e-12, band and joint set < 1e-14, no face outside the validated domain, finite
      states, conservation on the periodic tests;
   b. the dump: x8 of an initial state against an independent numpy implementation of SPEC section 2 (16 fields per
      face with a 9-input network); (a, s2) of the last step of full runs = netio.forward on the dumped x0..x8 and the
      mapping of section 14;
   c. the level of map3 on uniform states (constant-output networks, one step, fct=0): mu(a = -1) is the lower edge of
      the exact band (Psi = 0, and Psi(mu - 1e-9) > 0), mu(a = +1) its upper end (mu = 1 with Psi(1) <= 0, or Psi = 0
      and Psi(mu + 1e-9) > 0), and mu is linear in a between them (a = -0.5, 0, 0.5); at rest (nu = 0) mu = (a + 1) / 2,
      where map2 gives mu = 0 up to a = 0;
   d. S2MAX reproduced by the 9-input corner network under map3 (sod, smooth; converged solves, 1e-12);
   e. the refused configurations exit with status 2: map3 with picard=2, with map2=1, with closure=mk, with dose=lw
      and dose=host; a network with 11 inputs is refused like any unusable weights file (status 1).
12. Round 4 (learned/SPEC.md, section 15; C++ only): the level as a dissipation floor (map4=1) and the gate on the
   deviation from the corner (gate8=<x8>), on the round-4 host:
   a. the two random 9-input networks with map4=1 gate8=0.4 on the cases of check 10: the checks of 11a;
   b. the dump: (a, s2) of the last step of full runs = netio.forward on the dumped x0..x8, the gate and the mapping
      of section 15 (the gate closed, partly open and open on faces of each run);
   c. the level of map4 on uniform states (constant-output networks without the gate, one step, fct=0): mu(a) =
      min(mu_top, max(mu_lo, MU4(a))) with MU4(a) = expm1(3 (a + 1)) / expm1(6), mu_lo = mu(-1) the lower edge of the
      exact band and mu_top = mu(+1) its upper end; bit for bit the frontier's level where MU4(a) <= mu_lo and the
      top's where MU4(a) >= mu_top; at rest mu = MU4(a);
   d. the gate: on uniform states (x8 = 0) the dose of any constant-output network is the corner exactly (a = -1,
      s2 = 0.75 (1 - x0^2), mu = the frontier's); a random network on a wave of 200 cells per wavelength is S2MAX
      (converged solves, 1e-12) and on 8 cells per wavelength it is not; gate8=0 and map4=0 write the same output
      file as no key;
   e. S2MAX reproduced by the 9-input corner network under map4 with the gate (sod, smooth; converged solves, 1e-12);
   f. the refused configurations exit with status 2: map4 with picard=2, with map2=1, with map3=1, with closure=mk,
      with dose=lw; gate8 negative, NaN, infinite or not a number; gate8 with a dose that is not a mapped network
      dose; gate8 with an 8-input network.
13. Round 4 (learned/SPEC.md, section 16; C++ only): the map4 floor in units of a face Courant number (floornu=1),
   the largest within floorw faces (the round-4 networks: floorw=8) or of all faces (floorw = 0), on the round-4
   host:
   a. the two random 9-input networks with map4=1 gate8=0.4 floornu=1, and with floorw=8 as well, on the cases of
      check 10: the checks of 11a;
   b. on uniform states (constant-output networks without the gate, one step, fct=0), where every face has the
      largest Courant number: mu(a) = min(mu_top, max(mu_lo, x0 MU4(a))) with the band edges of check 12c, the same
      bit for bit with floorw=8; where nothing moves the unit is lam SMALL, round-off: mu <= 1e-12 whatever a;
   c. two gases side by side at speeds 0.2 and 1 (one step, fct=0): at every face, of the slow gas too,
      mu = min(mu_top, max(mu_lo, numax MU4(a))) with numax the largest x0 of the step and the band edges of the
      face from the runs at a = -1 and a = +1 without floornu; with a window (floorw = 1, 3, 8, 40; transmissive
      and periodic boundaries) the same with the largest x0 within floorw faces, computed here from the dump's x0
      (transmissive: the faces of the domain; periodic: modulo N), and a window over the domain is floorw = 0;
   d. a constant level on a contact in uniform flow, the time step shortened 4 times (cfl 0.025 to 0.00625): with
      floornu the error relative to S2MAX changes by less than 10 % (the dissipation per unit time does not depend
      on the step), without it it grows by more than 1.8 (the dissipation per step does not); and the floor is
      local with the window: before the two waves of the blast meet, the slower one (the tube 1, 0, 0.01 | 1, 0,
      100) has the same error inside the blast and alone at the same time step (within 2 %, constant level 0.5),
      where the unit of all faces gives more than 1.5 times the error;
   e. S2MAX reproduced by the 9-input corner network with floorw=8 (sod, smooth; converged solves, 1e-12);
      floornu=0 writes the same output file as no key, and floorw=0 and floorw=1000 the same as floornu=1 alone;
   f. the refused configurations: floornu without map4 (with map2, with map3, with no mapping, with a dose other
      than net); floorw without floornu, negative, not an integer, not a number; floordu without floornu;
   g. floordu=1, the velocity range of the window as the unit (the round-4 networks: floorw=4 floordu=1): the two
      gases of c, mu = min(mu_top, max(mu_lo, nuw MU4(a))) with nuw = min(1, lam (max u - min u)) over the cells at
      the faces within floorw faces, computed here from the initial velocities (floorw = 1, 3, 4, 40 and 0;
      transmissive and periodic boundaries): lam 0.8 at the faces within floorw of a jump, nothing elsewhere;
   h. on the contact of d (a gas that moves as a whole) constant levels 0, 0.5 and 1 give the states of the level
      -1 bit for bit (cfl 0.4 and 0.025), where the unit of the largest x0 does not; a constant level 0.5 on sod,
      the step shortened 4 times: the error relative to S2MAX grows by less than 1.05 and stays below 1.05 (per
      step: by more than 1.2);
   i. the slower wave of the blast as in d: the same error in the blast and alone with the window (within 2 %,
      and below 1.05 of S2MAX's), more than 1.5 times with the velocity range of all faces;
   j. the checks of 11a with floordu; S2MAX reproduced by the corner network (sod, smooth; 1e-12); floordu=0
      writes the same output file as no key.
14. Round 5 (learned/SPEC.md, sections 2 and 17; C++ only): 10-input networks (the monotonicity feature x9), with
   the keys of the round-4 networks (map4=1 gate8=0.4 floornu=1 floorw=4 floordu=1) on the round-4 host:
   a. two random 10-input networks (netio.init_random, sizes 10-32-32-2, seeds 1 and 2) on the cases of check 10:
      the checks of 11a;
   b. the dump (17 fields per face with a 10-input network): x9 of an initial state against an independent numpy
      implementation of SPEC section 2; on a single jump (sod, rpcontact) x9 = J / (J + 1e-6 rho_f) at the 17 faces
      within 8 faces of the jump and 0 elsewhere; on a wave of 200 cells per wavelength x9 > 0.9999 except at the
      faces within 7 faces of an extremum, on 8 cells per wavelength x9 < 0.2 everywhere;
   c. (a, s2) of the last step of full runs = netio.forward on the dumped x0..x9, the gate and the mapping of
      section 15;
   d. S2MAX reproduced by the 10-input corner network (sod, smooth; converged solves, 1e-12);
   e. a 9-input network with a row of zeros appended for x9 (netio.widen) writes the output file of the 9-input
      network bit for bit;
   f. a network with 11 inputs is refused (status 1).
15. Round 6 (learned/SPEC.md, sections 2 and 18; C++ only): 12-input networks (the front features x10, x11), with
   the keys of the round-4 networks on the round-4 host:
   a. two random 12-input networks (netio.init_random, sizes 12-32-32-2, seeds 1 and 2) on the cases of check 10:
      the checks of 11a;
   b. the dump (19 fields per face with a 12-input network): x10, x11 of an initial state after one step of a given
      lam = dt / dx (startup=0, cfl=0.9, T = lam dx) against an independent numpy implementation of SPEC section 2, on
      density waves in a uniform flow (the mask follows x9), on jumps at rest and on density jumps whose two sides
      move at speeds that differ by lam du = 0.002, 0.005 and 0.025 (the mask partly open, half open and closed);
      the cases hold faces with the mask 1, between 0 and 1, and 0; on a single jump in a gas that moves as a whole
      x10 = x11 = 1 (to 1e-5) at the jump, > 0.99 at the 17 faces within 8 faces of it and 0 elsewhere;
   c. (a, s2) of the last step of full runs = netio.forward on the dumped x0..x11, the gate and the mapping of
      section 15 (smooth, contact, sod, lax);
   d. S2MAX reproduced by the 12-input corner network (sod, smooth, contact; converged solves, 1e-12);
   e. a 10-input network with two rows of zeros appended for x10, x11 (netio.widen) writes the output file of the
      10-input network bit for bit;
   f. networks with 11 and 13 inputs are refused (status 1).
16. Round 7 (learned/SPEC.md, section 19; C++ only): the gate on the window mean of x8, gate8win=8 with the keys
   of the round-4 networks on the round-4 host, and the dead zone of the gate, gate8lo=0.2:
   a. the two random 12-input networks of check 15 with gate8win=8 on the cases of check 10: the checks of 11a;
   b. (a, s2) of the last step of full runs = netio.forward on the dumped x0..x11, the gate on the window mean of the
      dumped x8 (numpy, face by face) and the mapping of section 15 (smooth, contact, sod, lax), with gate8win=8,
      with gate8lo=0.2 and with gate8win=4 gate8lo=0.2; the corner bit for bit where the gate's argument is 0 or
      inside the dead zone; the argument changes by at most 1 / (2 W + 1) from a face to the next (smooth, periodic;
      1 / (W + 2) on the Riemann problems, whose windows are cut at the boundaries); every run holds faces with the
      gate open, closed (the Riemann problems; on smooth a window leaves none) and partly open (but contact under
      the dead zone alone), and with a window faces where it moves the gate of round 4 by more than 0.05;
   c. with the dead zone (alone and with a window) a random network is S2MAX on waves of 100 and 66.7 cells per
      wavelength (x8 = 0.0015 and 0.118, in the dead zone; converged solves, 1e-12), where the same network with the
      gate of round 4 is not, and it is not S2MAX on a wave of 40 cells per wavelength (x8 = 0.266);
   d. gate8win=0 and gate8lo=0 write the output file of the run without the keys;
   e. refused: gate8win negative, not an integer or not a number; gate8lo negative, NaN, infinite or not a number;
      gate8lo >= gate8; either key without a gate;
   f. the loop of the gate on resolved waves (learned/ROUND7.md): the final round-6 network of seed 2
      (learned/weights/round6/r6ds2_it250.txt) on the entropy wave of 100 cells per wavelength at cfl 0.1, T = 1:
      with the gate of round 4 its L1 density error is more than 1.3 times S2MAX's, with gate8win=8 at most 1.005
      times; on 66.7 cells per wavelength with gate8win=8 at most 0.9 times.
17. Round 8 (learned/SPEC.md, section 20; C++ only): the dose from the first step (sdose=1), the one-step control
   on the exact set (dose=lw s2opt=1 optwin=8: S2OPT) and under the closed gate of the network (gateopt=1 optwin=8),
   on the round-4 host:
   a. the two random 12-input networks of check 15 with the round-7 keys and gateopt=1 optwin=8 sdose=1, and S2OPT
      with sdose=1, on the cases of check 10: the checks of 11a;
   b. the one-step control against the exact amplification factor (numpy only): with mu_min from Psi by bisection,
      mu_min - nu^2 = kappa w^2 near the corner with kappa = 16 nu^2 (1 - nu^2) / (9 (3 + nu^2)) (within 3 % at
      w = 0.01); the control is a root of w^3 + A w - A / 4; on modes of 50 cells per wavelength and more its
      one-step error is within 5 % of the smallest over a scan of the frontier, at 33.3 cells within 10 % (nu from
      0.1 to 0.9);
   c. single modes, one step (startup=0): the dumped s2 / (1 - x0^2) of S2OPT is the control at (x0, sin^2(pi k / N))
      at every face, with and without the window (200 to 10 cells per wavelength, cfl 0.1, 0.5, 0.9), up to the
      regularisation t of R4 (1e-6 without the window, at the crests; 1e-7 with it);
   d. the dump of the last step of full runs (smooth, contact, sod, lax) against numpy, with the resolution Rw from
      the state before that step (trace=): s2 of S2OPT (the face's own R4, and optwin=8), and (a, s2) of the random
      networks with gateopt=1 = netio.forward on x0..x11, the gate on the window mean of x8, the blend with the
      control and the mapping of section 15; a = -1 exactly where the gate is closed;
   e. limits of the gate: on a wave of 200 cells per wavelength (the gate closed) a random network with gateopt=1 is
      S2OPT (converged solves, 1e-12) and differs from S2MAX; on a wave of 10 cells per wavelength (the gate open)
      it writes the output file of the run without gateopt;
   f. the dose from the first step: after one step from the initial state the dumped dose of S2MAX is the host's
      (a = 0, s2 = 0) without sdose and the corner with it, at the same Courant numbers; sdose=1 changes nothing
      with dose=host and nothing with startup=0; sdose=0, s2opt=0, gateopt=0 and optwin=0 write the output file of
      the run without the keys;
   g. resolved entropy waves at T = 1 with sdose=1 (N = 200): S2OPT's L1 density error relative to S2MAX's is the
      ratio of the one-step errors of the two controls within 0.03 (100 cells per wavelength at cfl 0.5, 50 at cfl
      0.9, 200 at cfl 0.1); at cfl 0.9 and 50 cells per wavelength S2MAX's own error with sdose=1 is at most 0.4 of
      its error with the host dose in the startup steps;
   h. the refused configurations: s2opt with dose=net or dose=ev, with s2f, with s2, with picard=2, with
      closure=mk; gateopt without a gate; optwin negative, not an integer, not a number, or without s2opt and
      gateopt;
   i. a trained network (learned/weights/round7/r7d_it250.txt) on waves of 200 and 100 cells per wavelength at cfl
      0.5, T = 1, sdose=1: with the round-7 keys its error is at least 0.98 of S2MAX's (the gate is closed), with
      gateopt=1 optwin=8 at most 0.86 and 0.77.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_suite as S   # noqa: E402
sys.path.insert(0, os.path.join(S.ROOT, "learned"))
import netio            # noqa: E402

FIX = ["ce=1", "jacobi=1", "warm=1", "picard=3"]
G, RHO_MIN, P_MIN, SMALL = 1.4, 1e-12, 1e-12, 1e-14   # imex1.hpp constants
NREC = 15                                              # dump record: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu


def spec_features(rho, q, E, eps, lam, periodic):
    """Face features x0..x7 and nu of learned/SPEC.md sections 1-2, from the stored conserved values (numpy)."""
    N = len(rho)
    rc = np.maximum(rho, RHO_MIN)
    uc = q / rc
    pc = np.maximum((G - 1.0) * (E - eps * 0.5 * q * q / rc), P_MIN)
    f = np.arange(N + 1)

    def at(v, k):   # stencil cell c_k = f-2+k through the boundary condition
        i = f - 2 + k
        return v[i % N] if periodic else v[np.clip(i, 0, N - 1)]
    r0, r1, r2, r3 = (at(rc, k) for k in range(4))
    p0, p1, p2, p3 = (at(pc, k) for k in range(4))
    u1, u2 = at(uc, 1), at(uc, 2)
    nu = lam * np.maximum(np.maximum(np.abs(u1), np.abs(u2)), SMALL)
    x = np.empty((N + 1, 8))
    x[:, 0] = np.minimum(nu, 1.0)
    x[:, 1] = np.clip(lam * (u2 - u1), -1.0, 1.0)
    x[:, 2] = np.abs(r2 - r1) / (r2 + r1)
    x[:, 3] = np.abs(p2 - p1) / (p2 + p1)
    r = 0.5 * (u1 + u2) / np.maximum(np.maximum(np.abs(u1), np.abs(u2)), SMALL)
    wu, wd = 0.5 + 0.5 * r, 0.5 - 0.5 * r

    def phi(a, b, ref):
        return 2 * a * b / (a ** 2 + b ** 2 + (1e-6 * ref) ** 2)
    for j, (v0, v1, v2, v3) in ((4, (r0, r1, r2, r3)), (6, (p0, p1, p2, p3))):
        DL, DC, DR, ref = v1 - v0, v2 - v1, v3 - v2, 0.5 * (v1 + v2)
        sl, sr = phi(DL, DC, ref), phi(DR, DC, ref)
        x[:, j] = wu * sl + wd * sr
        x[:, j + 1] = wu * sr + wd * sl
    return x, nu


# ------------------------------------------------------------------------------------------------------------------
# coupled-step stability (learned/SPEC.md, section 4.1)
# ------------------------------------------------------------------------------------------------------------------
DOMAINS = {   # (picard, ce, p2cap): (nu_a, M_a, M_b, nu_b) of ldo1d::stability_domain
    (3, 1, 1): (1.0, 1.5, 2.0, 0.7), (3, 0, 1): (1.0, 2.0, 3.0, 0.8), (2, 0, 1): (0.99, 1.0, 1.0, 0.45)}


def nu_limit(D, M):
    nu_a, M_a, M_b, nu_b = D
    if M <= M_a:
        return nu_a
    if M < M_b:
        return nu_a + (nu_b - nu_a) * ((M - M_a) / (M_b - M_a))
    return nu_b


def coupled_matrix(phis, nu, M, mu, s2, picard, ce):
    """Linearised one-step matrix of ldo1d::step in (rho, q, E) (DK closure, constant dose, FCT off) about
    rho0 = u0 = p0 = 1, eps = gamma M^2, dt = nu dx, vectorised over the wave numbers phis; written from ldo1d.hpp:
    explicit Rusanov advective step with diffusion number mu and the dispersion term -(1/6) s2 B2 on
    g = (q, q^2/rho, eps q^3/(2 rho^2)), then `picard` lagged Picard iterations (h, k from the previous iterate,
    p^(0) = pres(U^n)) and the reassembly (ce=0) or the conservative energy update with the last h (ce=1)."""
    phis = np.atleast_1d(np.asarray(phis, dtype=float))
    eps, lam, h0, gm1 = G * M * M, nu, G / (G - 1.0), G - 1.0
    s, S = np.sin(phis), np.sin(0.5 * phis) ** 2
    J = np.array([[0, 1, 0], [-1, 2, 0], [-eps, 1.5 * eps, 0]], dtype=complex)
    Mex = (1 - 2 * mu * S)[:, None, None] * np.eye(3)[None] - (1j * lam * s * (1 + (2 / 3) * s2 * S))[:, None, None] * J[None]
    lhs, ils = 1 / gm1 + lam ** 2 * s ** 2 * h0 / eps, 1j * lam * s
    out = np.zeros((len(phis), 3, 3), dtype=complex)
    for j in range(3):
        U = np.eye(3)[j].astype(complex)
        p = gm1 * (U[2] - eps * (U[1] - 0.5 * U[0])) * np.ones(len(phis), dtype=complex)
        Us = Mex @ U
        rs, qs, Es = Us[:, 0], Us[:, 1], Us[:, 2]
        qp, hl = qs, None
        for _ in range(picard):
            hl = h0 * (p - rs)
            p = (Es - eps * (qp - 0.5 * rs) - ils * (h0 * qs + hl)) / lhs
            qp = qs - ils / eps * p
        En = Es - ils * (h0 * qp + hl) if ce else p / gm1 + eps * (qp - 0.5 * rs)
        out[:, 0, j], out[:, 1, j], out[:, 2, j] = rs, qp, En
    return out


def cpp_matrix(nu, M, a, s2, picard, ce, p2cap=1, N=32, k=15, amps=(1e-6, 1e-7), tag="m", binary=None, dose=None):
    """One-step Fourier matrix of (rho, q, E) of main_ldo1d at mode k: test 'wave' with the wave in rho, u or p (+-amp,
    central differences, extrapolated linearly to amplitude 0 from two amplitudes: max(|u_L|, |u_R|) makes the
    response to a velocity wave non-smooth at O(amp)), one step of dt = nu dx (cfl=1, T = nu dx, startup=0, Mach guard
    off), dose const (a, s2), FCT off; converted to conserved inputs with d(rho, q, E)/d(rho, u, p) of the base state.
    dose: keys that replace the constant dose (a, s2 then unused), e.g. ["dose=lw", "s2f=1.0", "pos=1", "prelax=1"]."""
    dx = 1.0 / N
    keys = (dose if dose is not None else ["dose=const", f"a={a!r}", f"s2={s2!r}"]) + [
        "fct=0", "startup=0", "mguard=0", f"picard={picard}", f"ce={ce}", f"p2cap={p2cap}", "cfl=1", f"T={nu * dx!r}",
        f"k={k}", f"M={M!r}", "gtol=1e-13", f"grestart={N + 8}", "gmaxit=4000"] + (["jacobi=1", "warm=1"] if ce else [])
    tr = os.path.join(S.RUNS, f"{tag}.trace")
    out = os.path.join(S.RUNS, f"{tag}.bin")
    Bs = []
    for amp in amps:
        B = np.zeros((3, 3), dtype=complex)
        for j, var in enumerate(("rho", "u", "p")):
            fin, init = [], []
            for sgn in (1.0, -1.0):
                subprocess.run([binary or S.BIN, "wave", str(N), "ldo", *keys, f"var={var}", f"amp={sgn * amp!r}",
                                f"trace={tr}", f"out={out}"], check=True, capture_output=True)
                R = np.fromfile(tr).reshape(-1, 3 + 4 * N)
                assert len(R) == 2, "one step expected"
                R0, R1 = R[0, 3:].reshape(4, N), R[1, 3:].reshape(4, N)
                init.append((R0[0], R0[1] / R0[0], R0[3])[j])     # the perturbed primitive variable (rho, u, p)
                fin.append(R1[:3])                                # rho, q, E after the step
            dU, d_in = 0.5 * (fin[0] - fin[1]), 0.5 * (init[0] - init[1])
            B[:, j] = np.fft.fft(dU, axis=1)[:, k] / np.fft.fft(d_in)[k]
        Bs.append(B)
    a1, a2 = amps
    B = Bs[1] - a2 * (Bs[0] - Bs[1]) / (a1 - a2)
    eps = G * M * M
    Jp = np.array([[1, 0, 0], [1, 1, 0], [0.5 * eps, eps, 1 / (G - 1.0)]])
    return B @ np.linalg.inv(Jp)


def matrix_tol(M):
    """Attainable agreement of a measured one-step matrix with the model (relative to max(1, |G|)): about 1e-8 for
    M >= 0.1; at M = 0.01 the round-off of the low-Mach pressure coupling limits it to about 1.4e-5."""
    return 1e-6 if M >= 0.1 else 5e-5


def model_point(nu, a, s2, picard, p2cap=1):
    """(mu, s2) of the constant dose (a, s2) at face Courant number nu (s_of_level and the s2 clamp of SPEC section 4)."""
    cap2 = p2cap and picard == 2
    mu_hi = (1.0 if nu <= 0.77 else 0.994) if cap2 else 1.0
    a = min(1.0, max(-1.0, a))
    mu = nu if a == 0 else (nu + a * max(0.0, mu_hi - nu) if a > 0 else nu + a * (nu - nu * nu))
    lo, hi = (-2.0, 0.0) if cap2 else (-3.0, 0.75 * (1.0 - min(nu, 1.0) ** 2))
    return mu, min(hi, max(lo, s2))


def spec_mapping(x, layers, picard2_cap):
    """(a, s2) of SPEC section 4 from the features x (numpy forward pass of learned/netio.py)."""
    z = netio.forward(x, layers)
    a, t = np.tanh(z[:, 0]), np.tanh(z[:, 1])
    lo, hi = (-2.0, np.zeros(len(x))) if picard2_cap else (-3.0, 0.75 * (1.0 - x[:, 0] * x[:, 0]))
    return a, np.where(t >= 0, t * hi, -t * lo)


def run_dump(test, N, opts, tag):
    fn = os.path.join(S.RUNS, f"{test}_N{N}_{tag}.dump")
    d = S.run(test, N, "ldo", opts + [f"dump={fn}"], tag)
    d["dump"] = np.fromfile(fn).reshape(-1, NREC)
    return d


# ------------------------------------------------------------------------------------------------------------------
# pressure positivity (learned/SPEC.md, section 11)
# ------------------------------------------------------------------------------------------------------------------
P_EPS, THETA = 1e-7, 0.9                               # defaults of ldo1d::Params (peps=, ptheta=)
CONVERGED = ["gtol=1e-14", "gmaxit=100000"]           # with grestart=N+8: converged pressure solves (as the golden test)
POS_CASES = (   # label, test, keys, exact Riemann data (left, right, x0, T) or None (periodic: the waves interact)
    ("rptwoshocks cfl 0.25", "rptwoshocks", ["cfl=0.25"], ((1.0, 2.0, 0.1), (1.0, -2.0, 0.1), 0.5, 0.8)),
    ("rptwoshocks cfl 0.1", "rptwoshocks", ["cfl=0.1"], ((1.0, 2.0, 0.1), (1.0, -2.0, 0.1), 0.5, 0.8)),
    ("dblrare", "dblrare", [], ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.5, 0.15)),
    ("rp u=-+3 p=0.4", "rp", ["rL=1", "rR=1", "pL=0.4", "pR=0.4", "uL=-3", "uR=3", "T=0.15"],
     ((1.0, -3.0, 0.4), (1.0, 3.0, 0.4), 0.5, 0.15)),
    ("rp periodic u=+-2 p=0.1", "rp", ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=2", "uR=-2", "T=0.5"], None),
)


def run_pos(test, N, opts, tag, relax=False):
    """main_ldo1d, method ldo: output file (bytes, header, rho, u, p), the 'positivity:' line (dict; None if absent) and
    the number of faces outside the validated stability domain (the 'stability domain:' line; None if not validated);
    with relax=True also the 'fct relaxation:' line (SPEC section 13; dict, None if absent)."""
    out = os.path.join(S.RUNS, f"{tag}.bin")
    r = subprocess.run([S.BIN, test, str(N), "ldo", *opts, f"out={out}"], capture_output=True, text=True, check=True)
    with open(out, "rb") as f:
        data = f.read()
    raw = np.frombuffer(data, dtype=np.float64)
    n = int(raw[0])
    pos, outside, rel = None, None, None
    for ln in r.stdout.splitlines():
        if ln.startswith("positivity:"):
            pos = {k: float(v) for k, v in (t.split("=") for t in ln.split()[1:])}
        if ln.startswith("stability domain:") and "faces outside " in ln:
            outside = int(ln.split("faces outside ")[1].split(",")[0])
        if ln.startswith("fct relaxation:"):
            rel = {k: float(v) for k, v in (t.split("=") for t in ln.split()[2:])}
    d = dict(bytes=data, h=raw[:20], rho=raw[20:20 + n], state=raw[20:], steps=int(raw[4]), pos=pos, outside=outside)
    if relax:
        d["relax"] = rel
    return d


def pos_summary(d):
    """Floored cells and Newton iterations (mean per solve, max) of a pos=1 run (picard = 3 solves per step)."""
    ps = d["pos"]
    return (f"floored {int(ps['pos_floored_solve'])}/{int(ps['pos_floored_final'])} (solves/final), Newton "
            f"{ps['pos_newton'] / max(3 * d['steps'], 1):.3f}/{int(ps['pos_newton_max'])} (mean/max)")


# ------------------------------------------------------------------------------------------------------------------
# output mapping on the exact joint set (learned/SPEC.md, section 12)
# ------------------------------------------------------------------------------------------------------------------
S2_CAP = 1.45   # ldo1d::kS2CapFactor: the round-2 s2 range is [-3, 1.45 (1 - x0^2)]
CASES9 = ([(c[0], 400, []) for c in S.RIEMANN.values()]           # the cases of run_suite: 10 Riemann problems, smooth
          + [("smooth", 100, ["cfl=0.4"]), ("smooth", 100, ["cfl=0.95"]),
             ("smooth", 100, ["cfl=1"])])   # x0 within a few 1e-15 of 1 at the fastest face: band_capped, not band_1d


def corner_net():
    """netio.init_lw with output biases (-1, 0) and zero output weights: z = (-1, 0) at every face, so under map2 a = -1,
    s2 = s2_c = 0.75 (1 - x0^2) and mu = x0^2: S2MAX (dose=lw s2=0.75) up to the rounding of mu / lam (SPEC section 12)."""
    layers = netio.init_lw(out_bias=(-1.0, 0.0))
    layers[-1] = (np.zeros_like(layers[-1][0]), layers[-1][1])
    return layers


def psi_grid(mu, nu, s2, n=200001):
    """Psi(mu; nu, s2) = max over S in [0, 1] of Phi(S) = S mu^2 - mu + nu^2 (1 - S)(1 + (2/3) s2 S)^2 on a uniform grid
    of S (bands_first_order.hpp: |G|^2 - 1 = 4 S Phi(S) for the explicit amplification factor, stable iff Psi <= 0;
    Psi is convex in mu, so the admissible mu form the band [mu_min, mu_max]). The grid misses the maximum by < 1e-11."""
    S = np.linspace(0.0, 1.0, n)
    return float(np.max(S * mu * mu - mu + nu * nu * (1.0 - S) * (1.0 + (2.0 / 3.0) * s2 * S) ** 2))


def frontier_point(nu, M, c, N=32):
    """(x0, s2, mu) of dose=lw s2f=c on the round-2 host at the face Courant number nu: the pair the C++ computes with
    ldo1d::band_capped, read from the dump of one step of the uniform state (test wave with amp=0, the keys of cpp_matrix;
    every face alike)."""
    fn = os.path.join(S.RUNS, "v9_front.dump")
    subprocess.run([S.BIN, "wave", str(N), "ldo", "dose=lw", f"s2f={c!r}", *S.FIX2, "fct=0", "startup=0", "mguard=0",
                    "cfl=1", f"T={nu * (1.0 / N)!r}", f"M={M!r}", "amp=0", f"dump={fn}",
                    f"out={os.path.join(S.RUNS, 'v9_front.bin')}"], check=True, capture_output=True)
    D = np.fromfile(fn).reshape(-1, NREC)
    assert len(D) == N + 1 and all(np.ptp(D[:, j]) == 0.0 for j in (1, 10, 11, 12)), "uniform faces expected"
    return D[0, 1], D[0, 10], D[0, 12]


def check_map2(check, nets):
    """Check 9 (learned/SPEC.md, section 12) on the round-2 host S.FIX2; nets: the random networks of check 6."""
    # 9a. joint set, band and FCT bounds, validated domain: map2 with random networks, dose=lw s2f=c, the suite cases
    corner = os.path.join(S.BUILD, "net_corner_map2.txt")
    netio.save(corner, corner_net())
    configs = ([(f"map2=1 dose=net {os.path.basename(fn)}", ["dose=net", f"weights={fn}", "map2=1"]) for fn in nets]
               + [(f"dose=lw s2f={c}", ["dose=lw", f"s2f={c}"]) for c in (0.85, 1.0, 1.25, 1.45, 3.0)])
    names = [" ".join([test] + extra) for test, _, extra in CASES9]
    cap_bytes = {}
    for label, dose in configs:
        rows = []   # viol_joint, band violation, FCT violation, faces outside, finite, mean s2_eff, same as s2f=1.45
        for name, (test, N, extra) in zip(names, CASES9):
            d = run_pos(test, N, dose + S.FIX2 + extra, "v9_a")
            h = d["h"]
            if label == "dose=lw s2f=1.45":
                cap_bytes[name] = d["bytes"]
            rows.append((h[19], max(h[12], h[13]), h[16], d["outside"],
                         bool(np.all(np.isfinite(d["state"])) and np.all(np.isfinite(h))), h[18],
                         d["bytes"] == cap_bytes.get(name)))
        vj, vb, vf, s2m = (np.array([r[j] for r in rows], dtype=float) for j in (0, 1, 2, 5))
        outside = [r[3] for r in rows]
        good = (bool(np.all(vj < 1e-14) and np.all(vb < 1e-14) and np.all(vf < 1e-12))
                and all(o == 0 for o in outside) and all(r[4] for r in rows))
        info = (f"{len(rows)} cases: max viol_joint {vj.max():.1e} ({names[int(np.argmax(vj))]}), band {vb.max():.1e}, "
                f"FCT {vf.max():.1e} ({names[int(np.argmax(vf))]}), faces outside {sum(o or 0 for o in outside)}"
                f"{'' if all(o is not None for o in outside) else ' (domain not reported)'}, "
                f"{'finite' if all(r[4] for r in rows) else 'NON-FINITE'}, mean s2_eff {s2m.min():+.3f} .. {s2m.max():+.3f}")
        if label == "dose=lw s2f=3.0":   # clamped to the cap 1.45 (1 - x0^2): the runs of s2f=1.45, bit for bit
            same = all(r[6] for r in rows)
            good &= same
            info += f"; output files {'identical' if same else 'NOT identical'} to s2f=1.45 (the cap)"
        check(f"map2/s2f joint set, FCT bounds, domain (FIX2): {label}", good, info)
    # 9b. S2MAX reproduced: dose=lw s2f=0.75 and the corner network under map2 against dose=lw s2=0.75 (their mu differ
    # from S2MAX's at round-off). At the default gtol the pressure solves are accurate to the GMRES tolerance only, and
    # their error responds to round-off differences of the input at that level, so the difference grows (smooth cfl 0.4:
    # from one ulp at the first step with s2 to 3.3e-12 at T; 6e-14 with gtol 1e-14). So sod and smooth are checked on
    # converged solves (gtol 1e-14, as check 8b), and the default-gtol differences are reported for every case.
    def s2max_diff(test, N, keys, tag):
        """(max over rho, u, p of max |diff| / max |S2MAX|, steps - S2MAX steps) for s2f=0.75 and the corner network."""
        ref = run_pos(test, N, ["dose=lw", "s2=0.75"] + keys, f"{tag}_s2max")
        out = []
        for dose in (["dose=lw", "s2f=0.75"], ["dose=net", f"weights={corner}", "map2=1"]):
            d = run_pos(test, N, dose + keys, tag)
            A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
            out.append((float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)])),
                        d["steps"] - ref["steps"]))
        return out

    def fmt(n, rel):
        (r1, s1), (r2, s2_) = rel[n]
        return f"{n} {r1:.1e} / {r2:.1e}" + ("" if s1 == s2_ == 0 else f" (steps {s1:+d} / {s2_:+d})")
    rel = {n: s2max_diff(test, N, S.FIX2 + extra, "v9_b") for n, (test, N, extra) in zip(names, CASES9)}
    strict = [(n, case) for n, case in zip(names, CASES9) if case[0] in ("sod", "smooth")]   # no chaotic FCT flips there
    relc = {n: s2max_diff(test, N, S.FIX2 + extra + CONVERGED + [f"grestart={N + 8}"], "v9_bc")
            for n, (test, N, extra) in strict}
    check("S2MAX reproduced by s2f=0.75 and the map2 corner network: sod, smooth (converged solves)",
          all(r <= 1e-12 and ds == 0 for n in relc for r, ds in relc[n]),
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX| (s2f=0.75 / corner network), gtol 1e-14: "
          + "; ".join(fmt(n, relc) for n in relc) + " (tolerance 1e-12, same steps)")
    print("      S2MAX vs s2f=0.75 / corner network, default gtol (FCT decisions at round-off can flip, except on sod and "
          "smooth): " + "; ".join(fmt(n, rel) for n in names))
    # 9c. frontier points: the C++ pair (mu_min, s2), the C++ one-step Fourier matrix against the model, spectral radii
    D3 = DOMAINS[(3, 1, 1)]
    phis = np.linspace(1e-3, np.pi, 721)
    N32 = 32
    psi_at, psi_below, s2_exact, worst_mat, worst_cpp, worst_mod, nmat, modes = 0.0, np.inf, True, 0.0, -1.0, -1.0, 0, set()
    for c in (1.0, 1.45):
        for M in (0.1, 1.0, 5.0):
            for frac in (1.0, 0.9, 0.6, 0.3):
                nu = min(frac * nu_limit(D3, M), 0.9999)   # (a velocity wave needs nu (1 + amp) < 1 for one step)
                x0, s2, mu = frontier_point(nu, M, c, N=N32)
                n = 1.0 - x0 * x0
                s2_exact &= bool(s2 == min(S2_CAP * n, max(-3.0, c * n)) and s2 > 0.75 * n)   # beyond the corner
                psi_at = max(psi_at, abs(psi_grid(mu, x0, s2)))        # mu admissible (Psi = 0: on the frontier) ...
                psi_below = min(psi_below, psi_grid(mu - 1e-9, x0, s2))   # ... and mu - 1e-9 not: mu = mu_min to 1e-9
                worst_mod = max(worst_mod, np.abs(np.linalg.eigvals(coupled_matrix(phis, nu, M, mu, s2, 3, 1))).max() - 1.0)
                rk = [np.abs(np.linalg.eigvals(coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2, 3, 1)[0])).max()
                      for k in range(1, N32 // 2 + 1)]
                for k in sorted({15, 1 + int(np.argmax(rk))}):   # check 7's mode and the least damped one
                    Gc = cpp_matrix(nu, M, None, None, 3, 1, 1, N=N32, k=k, tag="v9_mode",
                                    dose=["dose=lw", f"s2f={c!r}", "pos=1", "prelax=1"])
                    Gm = coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2, 3, 1)[0]
                    worst_mat = max(worst_mat, float(np.abs(Gc - Gm).max() / max(1.0, np.abs(Gm).max())) / matrix_tol(M))
                    worst_cpp = max(worst_cpp, np.abs(np.linalg.eigvals(Gc)).max() - 1.0)
                    nmat += 1
                    modes.add(k)
    check("frontier points (dose=lw s2f=1, 1.45): C++ (mu, s2) = (mu_min(x0, s2), c (1 - x0^2)) clamped",
          s2_exact and psi_at <= 1e-10 and psi_below > 0.0,
          f"24 points (M = 0.1, 1, 5; nu = 1, 0.9, 0.6, 0.3 x nu_limit(M), at most 0.9999): s2 exact, max |Psi(mu)| = "
          f"{psi_at:.1e}, min Psi(mu - 1e-9) = {psi_below:+.1e} (Psi of bands_first_order on a grid of 200001 S)")
    check("frontier points: C++ one-step matrix = linear model inside the validated domain", worst_mat <= 1.0,
          f"max |G_cpp - G_model| / max(1, |G|) / tol = {worst_mat:.2f} (tol 1e-6; {nmat} matrices, modes k = "
          f"{', '.join(str(k) for k in sorted(modes))} of 32: 15 and the least damped mode of the model)")
    check("frontier points: spectral radius <= 1 + 1e-9 (C++ matrix; model over 721 phi)",
          worst_cpp <= 1e-9 and worst_mod <= 1e-9, f"max(rho - 1): C++ {worst_cpp:.1e}, model {worst_mod:.1e}")
    # 9d. refused configurations: exit status 2 with the message of their rule; without the refused key they run
    w = f"weights={nets[0]}"
    lw2 = ["dose=lw"] + S.FIX2
    refused9 = (   # keys, the key whose removal makes the configuration valid, expected message (stderr)
        (["dose=net", w, "map2=1", "ce=0", "picard=2"], "map2=1", "map2 needs picard = 3"),
        (["dose=lw", "s2f=1", "ce=0", "picard=2"], "s2f=1", "s2f needs picard = 3"),
        (["dose=net", w, "map2=1", "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (["dose=net", w, "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (["dose=ev", "cev=1", "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (lw2 + ["s2f=1", "s2=0.5"], "s2=0.5", "s2f and s2 exclude each other"),
        (lw2 + ["s2f=inf"], "s2f=inf", "s2f must be finite"),
        (lw2 + ["s2f=-inf"], "s2f=-inf", "s2f must be finite"),
        (lw2 + ["s2f=nan"], "s2f=nan", "s2f must be finite"),
        (lw2 + ["s2f=0.85x"], "s2f=0.85x", "bad value s2f=0.85x"),
        (lw2 + ["s2f="], "s2f=", "bad value s2f="),
        (["dose=net", w, "map2=1", "closure=mk", "picard=3"], "closure=mk", "need the DK closure"),
        (["dose=lw", "map2=1", "closure=mk", "picard=3"], "map2=1", "map2, map3 and s2f need the DK closure"),
        (["dose=lw", "s2f=1", "closure=mk", "picard=3"], "s2f=1", "map2, map3 and s2f need the DK closure"),
        (lw2 + ["map2=1"], "map2=1", "map2 and map3 are output mappings of the network dose"),
        (["dose=host", "map2=1"] + S.FIX2, "map2=1", "map2 and map3 are output mappings of the network dose"))
    res, good = [], True
    for keys, drop, msg in refused9:
        args = [S.BIN, "sod", "50", "ldo"]
        out = f"out={os.path.join(S.RUNS, 'v9_ref.bin')}"
        r = subprocess.run(args + keys + [out], capture_output=True, text=True)
        r0 = subprocess.run(args + [k for k in keys if k != drop] + [out], capture_output=True, text=True)
        ok_ = r.returncode == 2 and msg in r.stderr and r0.returncode == 0
        good &= ok_
        shown = " ".join([k for k in keys if not k.startswith("weights=") and k not in S.FIX2]
                         + (["FIX2"] if all(k in keys for k in S.FIX2) else [k for k in keys if k in S.FIX2]))
        res.append(f"[{shown}]:{r.returncode}{'' if ok_ else ' (' + r.stderr.strip() + f'; without {drop}: {r0.returncode})'}")
    check("map2/s2f: refused configurations exit with status 2 (their rule's message; without the key they run)", good,
          " ".join(res))


RELAX = ["fctrelax=0.25"]


def run_relax(test, N, opts, tag):
    """run_pos plus the 'fct relaxation:' line (dict; None if absent)."""
    return run_pos(test, N, opts, tag, relax=True)


def check_relax(check, nets):
    """Check 10 (learned/SPEC.md, section 13) on the round-2 host S.FIX2."""
    doses = [("LW-FCT", ["dose=lw"]), ("S2MAX", ["dose=lw", "s2=0.75"]),
             (f"map2 {os.path.basename(nets[0])}", ["dose=net", f"weights={nets[0]}", "map2=1"])]
    cases = list(CASES9) + [("smooth", 200, []), ("colliding", 1000, []), ("blast", 200, [])]
    periodic = {"smooth", "colliding", "blast"}
    for label, dose in doses:
        rows, fails = [], []
        for test, N, extra in cases:
            name = " ".join([test, str(N)] + extra)
            d = run_relax(test, N, dose + S.FIX2 + extra + RELAX, "v10")
            h = d["h"]
            good = (h[16] < 1e-12 and max(h[12], h[13]) < 1e-14 and h[19] < 1e-14 and d["outside"] == 0
                    and bool(np.all(np.isfinite(d["state"]))) and d["relax"] is not None)
            if test in periodic:   # mass, momentum, energy at t = 0 and t = T (header slots 5-10)
                rel = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
                good &= bool(rel.max() < 1e-12)
            if test == "smooth" and "cfl=0.4" in extra and label in ("LW-FCT", "S2MAX"):
                # the relaxation reaches the limiter there (at cfl = 1 LW-FCT and S2MAX translate exactly, and there is
                # nothing to limit)
                d0 = run_pos(test, N, dose + S.FIX2 + extra, "v10_0")
                good &= float(np.max(np.abs(d["rho"] - d0["rho"]))) > 1e-6
            if not good:
                fails.append(name)
            rows.append((name, h[16], d["relax"]["relax_cells"] if d["relax"] else -1,
                         d["relax"]["relax_excess"] if d["relax"] else -1.0))
        vf = max(r[1] for r in rows)
        info = (f"{len(rows)} cases: max FCT violation {vf:.1e}, relaxed cells {sum(int(r[2]) for r in rows)} (smooth: "
                f"{sum(int(r[2]) for r in rows if r[0].startswith('smooth'))}), max excess over the plain bounds "
                f"{max(r[3] for r in rows):.1e}" + (f"; FAILED: {fails}" if fails else ""))
        check(f"FCT relaxation (FIX2 fctrelax=0.25): bounds, joint set, domain, conservation: {label}", not fails, info)
    # gain on smooth flow at cfl 0.4 (S2MAX, N = 100, 200, 400; exact solution = initial data)
    gains, good = [], True
    for N in (100, 200, 400):
        x = -1 + (np.arange(N) + 0.5) * 2 / N
        ref = 2 + np.sin(np.pi * x) ** 4
        e = [float(np.mean(np.abs(run_pos("smooth", N, ["dose=lw", "s2=0.75"] + S.FIX2 + ["cfl=0.4"] + k, "v10g")["rho"]
                                  - ref))) for k in ([], RELAX)]
        gains.append(e[1] / e[0])
        good &= e[1] <= 0.95 * e[0]
    check("FCT relaxation: S2MAX smooth cfl 0.4, L1(relaxed) / L1(plain) <= 0.95 (N = 100, 200, 400)", good,
          " ".join(f"{g:.3f}" for g in gains))
    # kappa = 1e-300: the relaxation selects cells but moves no bound (kappa |c| far below the bounds' round-off), so the
    # output file must be the plain run's bit for bit: the relaxation changes nothing but the bounds
    res, good = [], True
    for label, dose in doses:
        for test, N, extra in (("sod", 200, []), ("lax", 200, []), ("smooth", 100, ["cfl=0.4"]), ("blast", 200, [])):
            dt = run_relax(test, N, dose + S.FIX2 + extra + ["fctrelax=1e-300"], "v10t")
            d0 = run_pos(test, N, dose + S.FIX2 + extra, "v10p")
            ok_ = dt["bytes"] == d0["bytes"] and dt["relax"]["relax_cells"] > 0
            good &= ok_
            res.append(f"{label} {test}: {int(dt['relax']['relax_cells'])} cells {'same' if ok_ else 'DIFFERENT'}")
    check("FCT relaxation: kappa = 1e-300 relaxes cells and writes the plain run's output file", good, "; ".join(res))
    # fctrelax=0 is the plain run (same output file as without the key)
    same = all(run_pos(t, N, ["dose=lw", "s2=0.75"] + S.FIX2 + e + ["fctrelax=0"], "v10z")["bytes"]
               == run_pos(t, N, ["dose=lw", "s2=0.75"] + S.FIX2 + e, "v10y")["bytes"]
               for t, N, e in (("sod", 200, []), ("smooth", 100, ["cfl=0.4"])))
    check("FCT relaxation: fctrelax=0 writes the output file of the run without the key", same, "sod, smooth cfl 0.4")
    # refusals
    lw2 = ["dose=lw"] + S.FIX2
    refused = ((lw2 + ["fctrelax=-0.1"], "fctrelax=-0.1", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=inf"], "fctrelax=inf", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=nan"], "fctrelax=nan", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=0.25x"], "fctrelax=0.25x", "bad value fctrelax=0.25x"),
               (lw2 + ["fctrelax=0.25", "fct=0"], "fct=0", "it needs fct=1"),
               (lw2 + ["fctrelax=0.25", "fctratio=1.5"], "fctratio=1.5", "fct_relax_ratio must be in [0, 1]"),
               (lw2 + ["fctrelax=0.25", "fctratio=-0.5"], "fctratio=-0.5", "fct_relax_ratio must be in [0, 1]"))
    res, good = [], True
    for keys, drop, msg in refused:
        args = [S.BIN, "sod", "50", "ldo"]
        out = f"out={os.path.join(S.RUNS, 'v10_ref.bin')}"
        r = subprocess.run(args + keys + [out], capture_output=True, text=True)
        r0 = subprocess.run(args + [k for k in keys if k != drop] + [out], capture_output=True, text=True)
        ok_ = r.returncode == 2 and msg in r.stderr and r0.returncode == 0
        good &= ok_
        note = '' if ok_ else ' (' + r.stderr.strip() + f'; without it: {r0.returncode})'
        res.append(f"[{drop}]:{r.returncode}{note}")
    check("FCT relaxation: refused configurations exit with status 2 (their rule's message; without the key they run)",
          good, " ".join(res))


# ------------------------------------------------------------------------------------------------------------------
# round 4: the resolution feature x8 and the level mapping map3 (learned/SPEC.md, sections 2 and 14)
# ------------------------------------------------------------------------------------------------------------------
X8_OCTAVES = 10.0   # ldo1d::kX8Octaves: x8 = 0 from 100 cells per wavelength up (R4 <= 2^-10)


def spec_x8(rho, periodic):
    """The resolution feature x8 of SPEC section 2 at every face (numpy), from the stored density: the cells f-3..f+2
    of rho_c = max(rho, RHO_MIN) through the boundary condition."""
    N = len(rho)
    rc = np.maximum(rho, RHO_MIN)
    f = np.arange(N + 1)

    def at(k):   # cell f + k
        i = f + k
        return rc[i % N] if periodic else rc[np.clip(i, 0, N - 1)]
    vm, v0, v1, v2, v3, v4 = (at(k) for k in (-3, -2, -1, 0, 1, 2))
    DL, DC, DR = v1 - v0, v2 - v1, v3 - v2
    T = (DR + DL) - 2.0 * DC                      # third difference at the face
    Sd = 0.5 * (DR - DL)                          # centred second difference
    e0, e1, e2, e3 = (vm + v1) - 2.0 * v0, (v0 + v2) - 2.0 * v1, (v1 + v3) - 2.0 * v2, (v2 + v4) - 2.0 * v3
    Q = 0.5 * ((e3 + e0) - (e2 + e1))             # centred fourth difference
    t = 1e-6 * (0.5 * (v1 + v2))
    R4 = 0.25 * np.sqrt((T * T + Q * Q) / (DC * DC + Sd * Sd + t * t))
    return np.where(R4 > 2.0 ** -X8_OCTAVES, np.minimum(1.0, 1.0 + np.log2(np.maximum(R4, 1e-300)) / X8_OCTAVES), 0.0)


def spec_mapping3(x, layers):
    """(a, s2) of SPEC section 14 (map3; the s2 of section 12) from the features x (numpy forward pass)."""
    z = netio.forward(x, layers)
    n = 1.0 - x[:, 0] * x[:, 0]
    sc = 0.75 * n
    s2 = np.where(z[:, 1] >= 0.0, sc + n * z[:, 1], sc + (sc + 3.0) * z[:, 1])
    return np.clip(z[:, 0], -1.0, 1.0), np.minimum(S2_CAP * n, np.maximum(-3.0, s2))


def const_net9(z0, z1):
    """A 9-input network with the outputs (z0, z1) at every face (zero output weights)."""
    layers = netio.init_lw9(out_bias=(float(z0), float(z1)))
    layers[-1] = (np.zeros_like(layers[-1][0]), layers[-1][1])
    return layers


def uniform_point(dose, nu, M, u0=None, N=32):
    """(x0, a, s2, mu) of a dose on the round-2 host at a uniform state: the dump of one step of length nu dx (test
    wave with amp=0 and fct=0, so alpha = 1 and mu_eff is the mapped level; every face alike). u0=0: the state at
    rest."""
    fn = os.path.join(S.RUNS, "v11_pt.dump")
    keys = [f"M={M!r}"] + ([] if u0 is None else [f"u0={u0!r}"])
    subprocess.run([S.BIN, "wave", str(N), "ldo", *dose, *S.FIX2, "fct=0", "startup=0", "mguard=0", "cfl=1",
                    f"T={nu * (1.0 / N)!r}", *keys, "amp=0", f"dump={fn}",
                    f"out={os.path.join(S.RUNS, 'v11_pt.bin')}"], check=True, capture_output=True)
    D = np.fromfile(fn).reshape(N + 1, -1)
    assert all(np.ptp(D[:, j]) == 0.0 for j in (1, 9, 10, 11, 12)) and D[0, 11] == 1.0, "uniform faces, alpha = 1"
    return D[0, 1], D[0, 9], D[0, 10], D[0, 12]


def random_nets9():
    """The two random 9-input networks of checks 11 and 12 (files in build/)."""
    nets9 = []
    for seed in (1, 2):
        fn = os.path.join(S.BUILD, f"net_random9_{seed}.txt")
        netio.save(fn, netio.init_random(sizes=netio.SIZES9, seed=seed))
        nets9.append(fn)
    return nets9


ROUND_OF_INPUTS = {9: 4, 10: 5, 12: 6}   # the round whose network has that many inputs


def round4_bounds(check, nets9, mapkeys, tag, n_in=9, rnd=None):
    """Checks 11a and 12a (and 13, 14a, 15a): random networks with n_in inputs with the mapping keys on the round-4 host, on
    the cases of check 10: joint set, band, relaxed FCT bounds, validated domain, finite states, conservation on the
    periodic tests."""
    host4 = S.FIX2 + RELAX
    cases = list(CASES9) + [("smooth", 200, []), ("colliding", 1000, []), ("blast", 200, [])]
    periodic = {"smooth", "colliding", "blast"}
    for fn in nets9:
        rows, fails = [], []
        for test, N, extra in cases:
            name = " ".join([test, str(N)] + extra)
            d = run_relax(test, N, ["dose=net", f"weights={fn}"] + mapkeys + host4 + extra, tag)
            h = d["h"]
            good = (h[16] < 1e-12 and max(h[12], h[13]) < 1e-14 and h[19] < 1e-14 and d["outside"] == 0
                    and bool(np.all(np.isfinite(d["state"]))) and d["relax"] is not None)
            if test in periodic:   # mass, momentum, energy at t = 0 and t = T (header slots 5-10)
                rel = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
                good &= bool(rel.max() < 1e-12)
            if not good:
                fails.append(name)
            rows.append((h[16], h[19], max(h[12], h[13]), h[14]))
        info = (f"{len(rows)} cases: max FCT violation {max(r[0] for r in rows):.1e}, viol_joint "
                f"{max(r[1] for r in rows):.1e}, band {max(r[2] for r in rows):.1e}, mean level a "
                f"{min(r[3] for r in rows):+.2f} .. {max(r[3] for r in rows):+.2f}"
                + (f"; FAILED: {fails}" if fails else ""))
        check(f"round {rnd or ROUND_OF_INPUTS[n_in]} ({' '.join(mapkeys)}, {n_in} inputs, FIX2 fctrelax=0.25): bounds, joint "
              f"set, domain, conservation: "
              f"{os.path.basename(fn)}", not fails, info)


def run_refused(refused, w, shown_as=None, tag="v11_ref"):
    """Refused configurations. Each row is (keys, the key whose removal makes the configuration valid, the expected
    message on stderr, the exit status): the run must exit with that status and message, and the configuration
    without the key must run (a weights key is replaced by w, not dropped). Returns (all good, one text per row)."""
    res, good = [], True
    shown_as = shown_as or {}
    for keys, drop, msg, status in refused:
        args = [S.BIN, "sod", "50", "ldo"]
        out = f"out={os.path.join(S.RUNS, tag + '.bin')}"
        r = subprocess.run(args + keys + [out], capture_output=True, text=True)
        kept = ([k if k != drop else w for k in keys] if drop.startswith("weights=")
                else [k for k in keys if k != drop])
        r0 = subprocess.run(args + kept + [out], capture_output=True, text=True)
        ok_ = r.returncode == status and msg in r.stderr and r0.returncode == 0
        good &= ok_
        shown = " ".join([shown_as.get(k, k) for k in keys if k != w and k not in S.FIX2]
                         + (["FIX2"] if all(k in keys for k in S.FIX2) else []))
        note = '' if ok_ else ' (' + r.stderr.strip() + f'; valid variant: {r0.returncode})'
        res.append(f"[{shown}]:{r.returncode}{note}")
    return good, res


def check_round4(check):
    """Check 11 (learned/SPEC.md, sections 2 and 14) on the round-4 host S.FIX2 + fctrelax=0.25."""
    host4 = S.FIX2 + RELAX
    nets9 = random_nets9()
    # 11a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets9, ["map3=1"], "v11")
    # 11b. the dump: x8 of an initial state (one step of length T1); 16 fields per face with a 9-input network
    T1 = 1e-7
    for test, N, per in (("colliding", 400, True), ("blast", 100, True), ("toromod", 200, False),
                         ("rpcontact", 100, False), ("smooth", 100, True)):
        d0 = S.run(test, N, "ldo", ["dose=host", "T=0"], "v11_f0")   # the initial state, no step
        fn = os.path.join(S.RUNS, "v11_f1.dump")
        S.run(test, N, "ldo", ["dose=net", f"weights={nets9[0]}", "map3=1"] + host4 + [f"T={T1}", f"dump={fn}"],
              "v11_f1")
        n = len(d0["rho"])                                           # (2 N cells for blast)
        raw = np.fromfile(fn)
        good = raw.size == (n + 1) * (NREC + 1)
        x8 = spec_x8(d0["rho"], per)
        err = float(np.max(np.abs(raw.reshape(n + 1, NREC + 1)[:, NREC] - x8))) if good else np.inf
        check(f"dump x8 = numpy SPEC section 2: {test} N={N}", good and err < 1e-12,
              f"max|dx8| = {err:.1e}; x8 in [{x8.min():.3f}, {x8.max():.3f}], {int(np.sum(x8 > 0))} of {n + 1} faces > 0")
    # 11b. the dump: (a, s2) of the last step of full runs = netio.forward on x0..x8 and the mapping of section 14
    for fn in nets9:
        layers = netio.load(fn)
        for test, N in (("smooth", 200), ("colliding", 1000), ("sod", 400)):
            dfn = os.path.join(S.RUNS, "v11_net.dump")
            d = S.run(test, N, "ldo", ["dose=net", f"weights={fn}", "map3=1"] + host4 + [f"dump={dfn}"], "v11_net")
            D = np.fromfile(dfn).reshape(-1, NREC + 1)
            a, s2 = spec_mapping3(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 1]], axis=1), layers)
            ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
            al = D[:, 11]
            check(f"dump (a, s2) = netio.forward + map3: {test} {os.path.basename(fn)}",
                  ea < 1e-13 and es < 1e-13 and al.min() >= 0.0 and al.max() <= 1.0
                  and np.array_equal(D[:, 13], al * D[:, 10]),
                  f"max|da|={ea:.1e} max|ds2|={es:.1e} a in [{D[:, 9].min():+.2f}, {D[:, 9].max():+.2f}] s2 in "
                  f"[{D[:, 10].min():+.2f}, {D[:, 10].max():+.2f}] viol_joint={d['viol_joint']:.1e}")
    # 11c. the level of map3 on uniform states: the band's lower edge at a = -1, its upper end at a = +1, linear between
    cfn = os.path.join(S.BUILD, "net_const9.txt")

    def level(z0, z1, nu, M, u0=None, m="map3=1"):
        netio.save(cfn, const_net9(z0, z1))
        return uniform_point(["dose=net", f"weights={cfn}", m], nu, M, u0)
    D3 = DOMAINS[(3, 1, 1)]
    lo_at, lo_below, top_ok, lin, s2_err, npts = 0.0, np.inf, True, 0.0, 0.0, 0
    for z1 in (0.0, 0.5, -0.4):
        for M in (0.1, 1.0, 5.0):
            for frac in (1.0, 0.6, 0.3):
                nu = min(frac * nu_limit(D3, M), 0.9999)
                pts = {z0: level(z0, z1, nu, M) for z0 in (-1.0, -0.5, 0.0, 0.5, 1.0)}
                x0, _, s2, mu_lo = pts[-1.0]
                mu_hi = pts[1.0][3]
                n = 1.0 - x0 * x0
                want = min(S2_CAP * n, max(-3.0, 0.75 * n + (n if z1 >= 0 else 0.75 * n + 3.0) * z1))
                s2_err = max(s2_err, abs(s2 - want))
                lo_at = max(lo_at, abs(psi_grid(mu_lo, x0, s2)))
                lo_below = min(lo_below, psi_grid(mu_lo - 1e-9, x0, s2))
                top_ok &= bool((mu_hi == 1.0 and psi_grid(1.0, x0, s2) <= 1e-10)
                               or (abs(psi_grid(mu_hi, x0, s2)) <= 1e-10 and psi_grid(mu_hi + 1e-9, x0, s2) > 0.0))
                for z0 in (-0.5, 0.0, 0.5):
                    lin = max(lin, abs(pts[z0][3] - (mu_lo + 0.5 * (z0 + 1.0) * (mu_hi - mu_lo))))
                    assert pts[z0][1] == z0 and pts[z0][2] == s2
                npts += 1
    check("map3 level on uniform states: band edges at a = -1, +1, linear between",
          s2_err < 1e-15 and lo_at <= 1e-10 and lo_below > 0.0 and top_ok and lin < 1e-14,
          f"{npts} states (z1 = 0, 0.5, -0.4; M = 0.1, 1, 5; nu = 1, 0.6, 0.3 x nu_limit(M)): max |Psi(mu(-1))| = "
          f"{lo_at:.1e}, min Psi(mu(-1) - 1e-9) = {lo_below:+.1e}, upper end {'ok' if top_ok else 'WRONG'}, max "
          f"deviation from the line at a = -0.5, 0, 0.5: {lin:.1e}, max |s2 - section 12| = {s2_err:.1e}")
    rest3 = [level(z0, 0.0, 0.5, 1.0, u0=0.0)[3] for z0 in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    rest2 = [level(z0, 0.0, 0.5, 1.0, u0=0.0, m="map2=1")[3] for z0 in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    check("map3 level at rest (nu = 0): mu = (a + 1) / 2; map2: mu = 0 up to a = 0",
          max(abs(m - 0.5 * (z0 + 1.0)) for m, z0 in zip(rest3, (-1.0, -0.5, 0.0, 0.5, 1.0))) < 1e-12
          and max(rest2[:3]) < 1e-12 and abs(rest2[3] - 0.5) < 1e-12 and abs(rest2[4] - 1.0) < 1e-12,
          "a = -1, -0.5, 0, 0.5, 1: map3 mu = " + " ".join(f"{m:.3g}" for m in rest3) + "; map2 mu = "
          + " ".join(f"{m:.3g}" for m in rest2))
    # 11d. S2MAX reproduced by the 9-input corner network under map3 (converged solves, as check 9b)
    corner9 = os.path.join(S.BUILD, "net_corner9_map3.txt")
    netio.save(corner9, const_net9(-1.0, 0.0))
    res, good = [], True
    for test, N, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"]), ("smooth", 100, ["cfl=0.95"])):
        keys = host4 + extra + CONVERGED + [f"grestart={N + 8}"]
        ref = run_pos(test, N, ["dose=lw", "s2=0.75"] + keys, "v11_s2max")
        d = run_pos(test, N, ["dose=net", f"weights={corner9}", "map3=1"] + keys, "v11_corner")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        r = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= r <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {r:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    check("S2MAX reproduced by the 9-input corner network under map3 (FIX2 fctrelax=0.25, converged solves)", good,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res) + " (tolerance 1e-12, same steps)")
    # 11e. refused configurations
    w = f"weights={nets9[0]}"
    net11 = os.path.join(S.BUILD, "net_random11.txt")
    netio.save(net11, netio.init_random(sizes=(11, 32, 32, 2), seed=1))
    refused = (   # keys, the key whose removal makes the configuration valid, expected message (stderr), exit status
        (["dose=net", w, "map3=1", "ce=0", "picard=2"], "map3=1", "map3 needs picard = 3", 2),
        (["dose=net", w, "map2=1", "map3=1"] + S.FIX2, "map2=1", "map2 and map3 exclude each other", 2),
        (["dose=net", w, "map3=1", "closure=mk", "picard=3"], "closure=mk", "need the DK closure", 2),
        (["dose=lw", "map3=1", "closure=mk", "picard=3"], "map3=1", "map2, map3 and s2f need the DK closure", 2),
        (["dose=lw", "map3=1"] + S.FIX2, "map3=1", "map2 and map3 are output mappings of the network dose", 2),
        (["dose=host", "map3=1"] + S.FIX2, "map3=1", "map2 and map3 are output mappings of the network dose", 2),
        # a weights file the binary cannot use: status 1, as an unreadable or malformed file (replaced, not dropped)
        (["dose=net", f"weights={net11}", "map3=1"] + S.FIX2, f"weights={net11}",
         "the network must have 8, 9, 10 or 12 inputs", 1))
    good, res = run_refused(refused, w, {f"weights={net11}": "11 inputs"})
    check("round 4: refused configurations exit with status 2, an 11-input network with 1 (the valid variant runs)", good,
          " ".join(res))


# ------------------------------------------------------------------------------------------------------------------
# round 4: the level as a dissipation floor (map4) and the gate (gate8) (learned/SPEC.md, section 15)
# ------------------------------------------------------------------------------------------------------------------
MU4_KAPPA = 6.0     # ldo1d::kMu4Kappa
GATE8 = 0.4         # the gate of the round-4 networks (train.py --gate8)
FLOORW = 8          # the window of the floor's unit, the largest x0 nearby (train.py --floor-w; SPEC section 16)
FLOORW_DU = 4       # the window of the round-4 networks, whose unit is the velocity range (floordu=1)


def mu4(a):
    """The dissipation floor of SPEC section 15: 0 at a = -1, 1 at a = +1, exponential between."""
    return np.expm1(0.5 * MU4_KAPPA * (a + 1.0)) / np.expm1(MU4_KAPPA)


def spec_mapping4(x, layers, gate8, gate8lo=0.0, xg=None):
    """(a, s2) of SPEC section 15 (the gate, then the s2 of section 12 and the gated level) from the features x0..x8
    (numpy forward pass); also the gate factor. gate8lo > 0: the gate with a dead zone of SPEC section 19; xg: the
    gate's argument (section 19: the window mean of x8; default x8 itself)."""
    z = netio.forward(x, layers)
    xg = x[:, 8] if xg is None else xg
    if gate8 > 0.0 and gate8lo > 0.0:
        g8 = np.minimum(1.0, np.maximum(0.0, (xg - gate8lo) / (gate8 - gate8lo)))
    else:
        g8 = np.minimum(1.0, xg / gate8) if gate8 > 0.0 else np.ones(len(x))
    z1 = g8 * z[:, 1]
    n = 1.0 - x[:, 0] * x[:, 0]
    sc = 0.75 * n
    s2 = np.where(z1 >= 0.0, sc + n * z1, sc + (sc + 3.0) * z1)
    return g8 * (np.clip(z[:, 0], -1.0, 1.0) + 1.0) - 1.0, np.minimum(S2_CAP * n, np.maximum(-3.0, s2)), g8


def check_round4b(check):
    """Check 12 (learned/SPEC.md, section 15) on the round-4 host S.FIX2 + fctrelax=0.25."""
    host4 = S.FIX2 + RELAX
    nets9 = random_nets9()
    m4 = ["map4=1", f"gate8={GATE8}"]
    # 12a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets9, m4, "v12")
    # 12b. the dump: (a, s2) of the last step of full runs = netio.forward on x0..x8, the gate and the mapping
    for fn in nets9:
        layers = netio.load(fn)
        for test, N in (("smooth", 200), ("colliding", 1000), ("sod", 400)):
            dfn = os.path.join(S.RUNS, "v12_net.dump")
            d = S.run(test, N, "ldo", ["dose=net", f"weights={fn}"] + m4 + host4 + [f"dump={dfn}"], "v12_net")
            D = np.fromfile(dfn).reshape(-1, NREC + 1)
            a, s2, g8 = spec_mapping4(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 1]], axis=1), layers, GATE8)
            ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
            al = D[:, 11]
            closed = g8 == 0.0
            corner = bool(np.all(D[closed, 9] == -1.0)
                          and np.all(D[closed, 10] == 0.75 * (1.0 - D[closed, 1] * D[closed, 1])))
            check(f"dump (a, s2) = netio.forward + gate + map4: {test} {os.path.basename(fn)}",
                  ea < 1e-13 and es < 1e-13 and al.min() >= 0.0 and al.max() <= 1.0 and corner
                  and np.array_equal(D[:, 13], al * D[:, 10]),
                  f"max|da|={ea:.1e} max|ds2|={es:.1e} a in [{D[:, 9].min():+.2f}, {D[:, 9].max():+.2f}] s2 in "
                  f"[{D[:, 10].min():+.2f}, {D[:, 10].max():+.2f}]; gate closed on {int(closed.sum())} faces (the corner "
                  f"bit for bit: {corner}), partly open on {int(np.sum((g8 > 0.0) & (g8 < 1.0)))}, open on "
                  f"{int(np.sum(g8 == 1.0))}; viol_joint={d['viol_joint']:.1e}")
    # 12c. the level of map4 on uniform states: mu = min(mu_top, max(mu_lo, MU4(a)))
    cfn = os.path.join(S.BUILD, "net_const9.txt")

    def level(z0, z1, nu, M, u0=None, keys=("map4=1",)):
        netio.save(cfn, const_net9(z0, z1))
        return uniform_point(["dose=net", f"weights={cfn}", *keys], nu, M, u0)
    D3 = DOMAINS[(3, 1, 1)]
    levels = (-1.0, -0.8, -0.5, -0.2, 0.0, 0.5, 0.9, 0.999, 1.0)
    lo_at, lo_below, top_ok, err, s2_err, npts = 0.0, np.inf, True, 0.0, 0.0, 0
    n_floor = n_inactive = n_top = 0
    inactive_exact = True
    for z1 in (0.0, 0.5, -0.4, 1.0):   # (z1 = 1 at M = 5, nu = nu_limit: the band ends below 1, at 0.9965)
        for M in (0.1, 1.0, 5.0):
            for frac in (1.0, 0.6, 0.3, 0.05):
                nu = min(frac * nu_limit(D3, M), 0.9999)
                pts = {z0: level(z0, z1, nu, M) for z0 in levels}
                x0, _, s2, mu_lo = pts[-1.0]
                mu_hi = pts[1.0][3]
                n = 1.0 - x0 * x0
                want = min(S2_CAP * n, max(-3.0, 0.75 * n + (n if z1 >= 0 else 0.75 * n + 3.0) * z1))
                s2_err = max(s2_err, abs(s2 - want))
                lo_at = max(lo_at, abs(psi_grid(mu_lo, x0, s2)))
                lo_below = min(lo_below, psi_grid(mu_lo - 1e-9, x0, s2))
                top_ok &= bool((mu_hi == 1.0 and psi_grid(1.0, x0, s2) <= 1e-10)
                               or (abs(psi_grid(mu_hi, x0, s2)) <= 1e-10 and psi_grid(mu_hi + 1e-9, x0, s2) > 0.0))
                for z0 in levels[1:-1]:
                    m = float(mu4(z0))
                    err = max(err, abs(pts[z0][3] - min(mu_hi, max(mu_lo, m))))
                    assert pts[z0][1] == z0 and pts[z0][2] == s2
                    if m <= mu_lo:
                        n_inactive += 1
                        inactive_exact &= bool(pts[z0][3] == mu_lo)
                    elif m >= mu_hi:
                        n_top += 1
                        assert pts[z0][3] == mu_hi
                    else:
                        n_floor += 1
                npts += 1
    check("map4 level on uniform states: mu = min(mu_top, max(mu_lo, MU4(a))), the band edges at a = -1, +1",
          s2_err < 1e-15 and lo_at <= 1e-10 and lo_below > 0.0 and top_ok and err < 1e-15 and inactive_exact
          and min(n_floor, n_inactive, n_top) > 0,
          f"{npts} states (z1 = 0, 0.5, -0.4, 1; M = 0.1, 1, 5; nu = 1, 0.6, 0.3, 0.05 x nu_limit(M)) x "
          f"{len(levels) - 2} levels: max |mu - formula| = {err:.1e}; the floor above the frontier and below the top at "
          f"{n_floor} points, at or below the frontier at {n_inactive} (mu = the frontier's bit for bit: "
          f"{inactive_exact}), at or above the top at {n_top} (mu = the top's bit for bit); max |Psi(mu(-1))| = "
          f"{lo_at:.1e}, min Psi(mu(-1) - 1e-9) = {lo_below:+.1e}, upper end "
          f"{'ok' if top_ok else 'WRONG'}, max |s2 - section 12| = {s2_err:.1e}")
    rest_a = (-1.0, -0.9, -0.6, -0.2, 0.0, 0.5, 1.0)
    rest = [level(z0, 0.0, 0.5, 1.0, u0=0.0)[3] for z0 in rest_a]
    check("map4 level at rest (nu = 0): mu = MU4(a)",
          max(abs(m - float(mu4(z0))) for m, z0 in zip(rest, rest_a)) < 1e-15,
          "a = " + ", ".join(f"{z0:g}" for z0 in rest_a) + ": mu = " + " ".join(f"{m:.5g}" for m in rest)
          + "; MU4 = " + " ".join(f"{float(mu4(z0)):.5g}" for z0 in rest_a))
    # 12d. the gate
    res, good = [], True
    for z0, z1 in ((0.5, 0.5), (1.0, -0.4), (-0.2, 0.3)):
        for nu, M in ((0.3, 0.1), (0.5, 1.0), (0.05, 0.3)):
            x0, a, s2, mu = level(z0, z1, nu, M, keys=m4)
            _, a0, s20, mu0 = level(-1.0, 0.0, nu, M, keys=("map4=1",))
            good &= bool(a == -1.0 and s2 == 0.75 * (1.0 - x0 * x0) and s2 == s20 and mu == mu0)
        res.append(f"z=({z0:g}, {z1:g})")
    check(f"gate8={GATE8} on uniform states (x8 = 0): the dose is the corner bit for bit", good,
          f"constant-output networks {', '.join(res)} at (nu, M) = (0.3, 0.1), (0.5, 1), (0.05, 0.3): a = -1, "
          f"s2 = 0.75 (1 - x0^2), mu = the level of the corner network without the gate")
    res, good = [], True
    for N, k, closed in ((200, 1, True), (64, 8, False)):
        keys = host4 + [f"k={k}", "amp=0.3", "T=0.2", "cfl=0.5"] + CONVERGED + [f"grestart={N + 8}"]
        ref = run_pos("wave", N, ["dose=lw", "s2=0.75"] + keys, "v12_wave_s2max")
        d = run_pos("wave", N, ["dose=net", f"weights={nets9[0]}"] + m4 + keys, "v12_wave_net")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        r = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= (r <= 1e-12 and d["steps"] == ref["steps"]) if closed else (r > 1e-6)
        res.append(f"{N // k} cells per wavelength (N={N}, k={k}, {d['steps']} steps): {r:.1e}")
    check(f"gate8={GATE8}: a random network is S2MAX on a resolved wave and is not on an unresolved one", good,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX| (converged solves): " + "; ".join(res)
          + " (required: <= 1e-12 with the same steps at 200 cells per wavelength, > 1e-6 at 8)")
    w = f"weights={nets9[0]}"
    same = []
    for keys_a, keys_b, name in ((["map4=1", "gate8=0"], ["map4=1"], "gate8=0"), (["map2=1", "map4=0"], ["map2=1"], "map4=0")):
        outs = []
        for j, keys in enumerate((keys_a, keys_b)):
            fn = os.path.join(S.RUNS, f"v12_same{j}.bin")
            subprocess.run([S.BIN, "sod", "100", "ldo", "dose=net", w, *keys, *host4, f"out={fn}"], check=True,
                           capture_output=True)
            outs.append(open(fn, "rb").read())
        same.append((name, outs[0] == outs[1]))
    check("gate8=0 and map4=0 write the same output file as no key (sod N=100, random 9-input network)",
          all(v for _, v in same), ", ".join(f"{n}: {'identical' if v else 'DIFFERENT'}" for n, v in same))
    # 12e. S2MAX reproduced by the 9-input corner network under map4 with the gate (converged solves, as check 9b)
    corner9 = os.path.join(S.BUILD, "net_corner9_map4.txt")
    netio.save(corner9, const_net9(-1.0, 0.0))
    res, good = [], True
    for test, N, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"]), ("smooth", 100, ["cfl=0.95"])):
        keys = host4 + extra + CONVERGED + [f"grestart={N + 8}"]
        ref = run_pos(test, N, ["dose=lw", "s2=0.75"] + keys, "v12_s2max")
        d = run_pos(test, N, ["dose=net", f"weights={corner9}"] + m4 + keys, "v12_corner")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        r = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= r <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {r:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    check(f"S2MAX reproduced by the 9-input corner network under map4 gate8={GATE8} (FIX2 fctrelax=0.25, converged "
          "solves)", good,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res) + " (tolerance 1e-12, same steps)")
    # 12f. refused configurations
    net8 = os.path.join(S.BUILD, "net_random8_v12.txt")
    netio.save(net8, netio.init_random(seed=1))
    w8 = f"weights={net8}"
    refused = (   # keys, the key whose removal makes the configuration valid, expected message (stderr), exit status
        (["dose=net", w, "map4=1", "ce=0", "picard=2"], "map4=1", "map4 needs picard = 3", 2),
        (["dose=net", w, "map4=1", "map2=1"] + S.FIX2, "map2=1", "map4 excludes map2 and map3", 2),
        (["dose=net", w, "map4=1", "map3=1"] + S.FIX2, "map3=1", "map4 excludes map2 and map3", 2),
        (["dose=net", w, "map4=1", "closure=mk", "picard=3"], "closure=mk", "need the DK closure", 2),
        (["dose=lw", "map4=1", "closure=mk", "picard=3"], "map4=1", "map4 needs the DK closure", 2),
        (["dose=lw", "map4=1"] + S.FIX2, "map4=1", "map4 is an output mapping of the network dose", 2),
        (["dose=host", "map4=1"] + S.FIX2, "map4=1", "map4 is an output mapping of the network dose", 2),
        (["dose=net", w, "map4=1", "gate8=-0.1"] + S.FIX2, "gate8=-0.1", "gate8 must be finite and >= 0", 2),
        (["dose=net", w, "map4=1", "gate8=nan"] + S.FIX2, "gate8=nan", "gate8 must be finite and >= 0", 2),
        (["dose=net", w, "map4=1", "gate8=inf"] + S.FIX2, "gate8=inf", "gate8 must be finite and >= 0", 2),
        (["dose=net", w, "map4=1", "gate8=x"] + S.FIX2, "gate8=x", "bad value gate8=x", 2),
        (["dose=lw", "s2=0.75", "gate8=0.4"] + S.FIX2, "gate8=0.4", "gate8 scales the outputs of the network dose", 2),
        (["dose=net", w, "gate8=0.4"] + S.FIX2, "gate8=0.4", "gate8 scales the outputs of the network dose", 2),
        (["dose=net", w8, "map2=1", "gate8=0.4"] + S.FIX2, "gate8=0.4", "gate8 needs a network with x8", 2),
        (["dose=net", w8, "map4=1", "gate8=0.4"] + S.FIX2, "gate8=0.4", "gate8 needs a network with x8", 2))
    good, res = run_refused(refused, w, {w8: "8 inputs"}, tag="v12_ref")
    check("round 4 (map4, gate8): refused configurations exit with status 2 (the valid variant runs)", good,
          " ".join(res))


def check_floornu(check):
    """Check 13 (learned/SPEC.md, section 16) on the round-4 host S.FIX2 + fctrelax=0.25: the map4 floor in units of
    a face Courant number, the largest within floorw faces (the round-4 networks: 8) or of all faces (floorw = 0)."""
    host4 = S.FIX2 + RELAX
    nets9 = random_nets9()
    m5 = ["map4=1", f"gate8={GATE8}", "floornu=1"]
    m6 = m5 + [f"floorw={FLOORW}"]
    w = f"weights={nets9[0]}"
    # 13a. joint set, band, relaxed FCT bounds, validated domain, conservation: the unit of all faces and the window
    round4_bounds(check, nets9, m5, "v13")
    round4_bounds(check, nets9, m6, "v13w")
    # 13b. uniform states: every face has the largest Courant number, mu = min(mu_top, max(mu_lo, x0 MU4(a)))
    cfn = os.path.join(S.BUILD, "net_const9.txt")

    def level(z0, z1, nu, M, u0=None, keys=("map4=1", "floornu=1")):
        netio.save(cfn, const_net9(z0, z1))
        return uniform_point(["dose=net", f"weights={cfn}", *keys], nu, M, u0)
    D3 = DOMAINS[(3, 1, 1)]
    levels = (-0.8, -0.5, -0.2, 0.0, 0.5, 0.9, 0.999, 1.0)
    err, npts, n_floor, n_inactive, n_top, exact, same_w = 0.0, 0, 0, 0, 0, True, True
    for z1 in (0.0, 0.5, -0.4):
        for M in (0.1, 1.0, 5.0):
            for frac in (1.0, 0.6, 0.3, 0.05):
                nu = min(frac * nu_limit(D3, M), 0.9999)
                x0, _, s2, mu_lo = level(-1.0, z1, nu, M, keys=("map4=1",))
                mu_hi = level(1.0, z1, nu, M, keys=("map4=1",))[3]
                for z0 in levels:
                    x0f, a, s2f, mu = level(z0, z1, nu, M)
                    assert x0f == x0 and a == z0 and s2f == s2
                    if z1 == 0.0 and frac in (1.0, 0.05):   # a uniform state: the window's unit is the same x0
                        same_w &= bool(level(z0, z1, nu, M, keys=("map4=1", "floornu=1", f"floorw={FLOORW}"))[3] == mu)
                    m = x0 * float(mu4(z0))
                    err = max(err, abs(mu - min(mu_hi, max(mu_lo, m))))
                    if m <= mu_lo:
                        n_inactive += 1
                        exact &= bool(mu == mu_lo)
                    elif m >= mu_hi:
                        n_top += 1
                        exact &= bool(mu == mu_hi)
                    else:
                        n_floor += 1
                npts += 1
    rest_a = (-1.0, -0.6, 0.0, 0.5, 1.0)
    rest = [level(z0, 0.0, 0.5, 1.0, u0=0.0) for z0 in rest_a]
    x0_rest = rest[0][0]   # lam SMALL: the unit of a state in which nothing moves
    rest = [r[3] for r in rest]
    check("floornu on uniform states: mu = min(mu_top, max(mu_lo, x0 MU4(a))); at rest no dissipation",
          err < 1e-15 and exact and min(n_floor, n_inactive) > 0 and x0_rest < 1e-12
          and all(m <= x0_rest for m in rest) and same_w,
          f"{npts} states (z1 = 0, 0.5, -0.4; M = 0.1, 1, 5; nu = 1, 0.6, 0.3, 0.05 x nu_limit(M)) x {len(levels)} "
          f"levels: max |mu - formula| = {err:.1e}; the floor above the frontier and below the top at {n_floor} "
          f"points, at or below the frontier at {n_inactive}, at or above the top at {n_top} (the edge's level bit "
          f"for bit: {exact}); at rest (a = " + ", ".join(f"{z0:g}" for z0 in rest_a) + "): mu = "
          + " ".join(f"{m:.3g}" for m in rest) + f" (numax = lam SMALL = {x0_rest:.3g}); floorw={FLOORW} gives the "
          f"same mu bit for bit: {same_w}")
    # 13c. two speeds: the unit is the largest Courant number of the step, at the faces of the slow gas too
    N = 64

    def two_speeds(z0, keys, nu=0.5, bc=None):
        netio.save(cfn, const_net9(z0, 0.0))
        dfn = os.path.join(S.RUNS, "v13_two.dump")
        subprocess.run([S.BIN, "rp", str(N), "ldo", "dose=net", f"weights={cfn}", *keys, *S.FIX2, "fct=0", "startup=0",
                        "mguard=0", "cfl=1", f"T={nu * (1.0 / N)!r}", "rL=1.0", "uL=0.2", "pL=1.0", "rR=1.0", "uR=1.0",
                        "pR=1.0", "x0=0.5", f"dump={dfn}", f"out={os.path.join(S.RUNS, 'v13_two.bin')}"]
                       + ([f"bc={bc}"] if bc else []), check=True, capture_output=True)
        return np.fromfile(dfn).reshape(N + 1, -1)
    lo, hi = two_speeds(-1.0, ["map4=1"]), two_speeds(1.0, ["map4=1"])
    numax = float(lo[:, 1].max())
    slow = lo[:, 1] < 0.5 * numax
    err, err_slow_only, differs = 0.0, 0.0, False
    for z0 in (-0.8, -0.5, -0.2, 0.0, 0.5, 0.9, 1.0):
        D, D4 = two_speeds(z0, ["map4=1", "floornu=1"]), two_speeds(z0, ["map4=1"])
        assert np.array_equal(D[:, 1], lo[:, 1]) and np.all(D[:, 11] == 1.0) and np.all(D[:, 9] == z0)
        want = np.minimum(hi[:, 12], np.maximum(lo[:, 12], numax * float(mu4(z0))))
        err = max(err, float(np.max(np.abs(D[:, 12] - want))))
        err_slow_only = max(err_slow_only, float(np.max(np.abs(D[slow, 12] - want[slow]))))
        differs |= bool(np.any(D[slow, 12] != D4[slow, 12]))
    check("floornu with two speeds: mu = min(mu_top, max(mu_lo, numax MU4(a))) at every face",
          err < 1e-15 and int(slow.sum()) > N // 4 and int((~slow).sum()) > N // 4 and differs
          and abs(numax - 0.5) < 1e-12,
          f"rp N={N}, u = 0.2 | 1, one step of 0.5 dx: numax = {numax:.6f}; {int(slow.sum())} faces of the slow gas "
          f"(x0 = {float(lo[slow, 1].max()):.3f}), {int((~slow).sum())} others; 7 levels: max |mu - formula| = "
          f"{err:.1e} (slow faces {err_slow_only:.1e}); differs from the floor per step there: {differs}")
    # 13c'. the window: the unit of a face is the largest x0 within W faces of it (transmissive: the faces of the
    # domain; periodic: modulo N, where the second jump of the periodic rp sits at face 0 = face N)
    res, good = [], True
    for bc in (None, "periodic"):
        lo, hi = two_speeds(-1.0, ["map4=1"], bc=bc), two_speeds(1.0, ["map4=1"], bc=bc)
        x0 = lo[:, 1]
        for W in (1, 3, FLOORW, 40):
            if bc == "periodic":
                xp = x0[:N]
                unit = np.array([max(xp[(f + k) % N] for k in range(-W, W + 1)) for f in range(N + 1)])
            else:
                unit = np.array([x0[max(0, f - W):f + W + 1].max() for f in range(N + 1)])
            if (2 * W + 1 >= N) if bc == "periodic" else (W >= N):
                assert np.all(unit == x0.max())
            err, n_slow_unit, n_fast_unit, differs = 0.0, 0, 0, False
            for z0 in (-0.5, 0.0, 0.5, 1.0):
                D = two_speeds(z0, ["map4=1", "floornu=1", f"floorw={W}"], bc=bc)
                D0 = two_speeds(z0, ["map4=1", "floornu=1"], bc=bc)
                assert np.array_equal(D[:, 1], x0) and np.all(D[:, 9] == z0)
                want = np.minimum(hi[:, 12], np.maximum(lo[:, 12], unit * float(mu4(z0))))
                err = max(err, float(np.max(np.abs(D[:, 12] - want))))
                differs |= bool(np.any(D[:, 12] != D0[:, 12]))
            n_slow_unit, n_fast_unit = int(np.sum(unit < 0.5 * x0.max())), int(np.sum(unit >= 0.5 * x0.max()))
            whole = n_slow_unit == 0
            good &= bool(err < 1e-15 and differs == (not whole) and n_fast_unit > 0
                         and (bc != "periodic" or (unit[0] == unit[N] and D[0, 12] == D[N, 12])))
            res.append(f"{bc or 'transmissive'} W={W}: {n_slow_unit} faces with the slow gas's unit, {n_fast_unit} "
                       f"with the fast one's, max |mu - formula| = {err:.1e}")
    check("floornu with a window: mu = min(mu_top, max(mu_lo, nuw MU4(a))), nuw the largest x0 within floorw faces",
          good, f"rp N={N}, u = 0.2 | 1, one step, 4 levels: " + "; ".join(res)
          + " (a window that covers the domain gives the unit of all faces)")
    # 13d. the dissipation per unit time does not depend on the time step
    Nc, cells = 200, 20.0
    Tc = cells / Nc
    xc = (np.arange(Nc) + 0.5) / Nc
    refc = np.where(xc < 0.3 + Tc, 1.0, 0.5)

    def contact(dose, cfl):
        d = S.run("rp", Nc, "ldo", dose + host4 + ["rL=1.0", "uL=1.0", "pL=1.0", "rR=0.5", "uR=1.0", "pR=1.0",
                                                 "x0=0.3", f"T={Tc!r}", f"cfl={cfl!r}"], "v13_contact")
        return float(np.mean(np.abs(d["rho"] - refc)))
    res, good = [], True
    for z0 in (0.0, 0.5):
        netio.save(cfn, const_net9(z0, 0.0))
        net = ["dose=net", f"weights={cfn}", "map4=1"]
        r = {}
        for cfl in (0.025, 0.00625):
            e0 = contact(["dose=lw", "s2=0.75"], cfl)
            r[cfl] = (contact(net + ["floornu=1"], cfl) / e0, contact(net, cfl) / e0)
        g_nu, g_step = r[0.00625][0] / r[0.025][0], r[0.00625][1] / r[0.025][1]
        good &= bool(g_nu < 1.1 and g_step > 1.8 and r[0.00625][0] < 2.0)
        res.append(f"a = {z0:g}: floornu {r[0.025][0]:.3f} -> {r[0.00625][0]:.3f} (x{g_nu:.3f}), per step "
                   f"{r[0.025][1]:.2f} -> {r[0.00625][1]:.2f} (x{g_step:.2f})")
    check("floornu: the dissipation of a constant level does not grow as the time step shrinks", good,
          f"contact in uniform flow, N={Nc}, {cells:g} cells crossed, L1(rho) / S2MAX at cfl 0.025 -> 0.00625: "
          + "; ".join(res) + " (required: floornu x < 1.1 and below 2, per step x > 1.8)")
    # 13d'. the floor is local: before the two waves of the blast meet, its slower wave is the shock tube
    # (1, 0, 0.01 | 1, 0, 100); with the window that wave has the same error inside the blast and alone (run at the cfl
    # that gives the same time step), with the unit of all faces the faster wave multiplies its floor by 3
    Nb, Tb = 800, 0.008
    xb = (np.arange(Nb) + 0.5) / Nb
    S.ucfg.EPS = 1.0
    reb = S.exact_riemann.solve(xb, Tb, 0.9, (1.0, 0.0, 0.01), (1.0, 0.0, 100.0))[0]
    selb = (xb > 0.6) & (xb < 0.999)

    def part(test, dose, keys):
        d = S.run(test, Nb, "ldo", dose + host4 + keys, "v13_local")
        return float(np.mean(np.abs(d["rho"][:Nb] - reb)[selb])), np.abs(d["u"][:Nb])
    eb, ub = part("blast", ["dose=lw", "s2=0.75"], [f"T={Tb!r}"])
    cfl_t = float(0.4 * ub[xb > 0.6].max() / ub.max())
    tube = ["rL=1.0", "uL=0.0", "pL=0.01", "rR=1.0", "uR=0.0", "pR=100.0", "x0=0.9", f"T={Tb!r}", f"cfl={cfl_t!r}"]
    r0 = eb / part("rp", ["dose=lw", "s2=0.75"], tube)[0]
    netio.save(cfn, const_net9(0.5, 0.0))
    rat = {}
    for lab, keys in (("window", ["map4=1", "floornu=1", f"floorw={FLOORW}"]), ("all faces", ["map4=1", "floornu=1"])):
        net = ["dose=net", f"weights={cfn}"] + keys
        rat[lab] = part("blast", net, [f"T={Tb!r}"])[0] / part("rp", net, tube)[0]
    check(f"floornu floorw={FLOORW}: the floor is local (the slower wave of the blast, in the blast and alone)",
          abs(r0 - 1.0) < 0.02 and abs(rat["window"] - 1.0) < 0.02 and rat["all faces"] > 1.5,
          f"blast N={Nb}, T={Tb:g}, L1(rho) on 0.6 < x < 1 against the exact tube, in the blast / alone at cfl "
          f"{cfl_t:.4f}: S2MAX {r0:.4f}; constant level 0.5: window {rat['window']:.4f} (required within 2 % of 1), "
          f"unit of all faces {rat['all faces']:.3f} (required > 1.5)")
    # 13e. S2MAX reproduced by the corner network; floornu=0 is no key
    corner9 = os.path.join(S.BUILD, "net_corner9_map4.txt")
    netio.save(corner9, const_net9(-1.0, 0.0))
    res, good = [], True
    for test, N_, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"]), ("smooth", 100, ["cfl=0.95"])):
        keys = host4 + extra + CONVERGED + [f"grestart={N_ + 8}"]
        ref = run_pos(test, N_, ["dose=lw", "s2=0.75"] + keys, "v13_s2max")
        d = run_pos(test, N_, ["dose=net", f"weights={corner9}"] + m6 + keys, "v13_corner")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        rr = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= rr <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {rr:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    outs = []
    for j, keys in enumerate((["map4=1", "floornu=0"], ["map4=1"], ["map4=1", "floornu=1", "floorw=0"],
                              ["map4=1", "floornu=1"], ["map4=1", "floornu=1", "floorw=1000"])):
        fnj = os.path.join(S.RUNS, f"v13_same{j}.bin")
        subprocess.run([S.BIN, "sod", "100", "ldo", "dose=net", w, *keys, *host4, f"out={fnj}"], check=True,
                       capture_output=True)
        outs.append(open(fnj, "rb").read())
    same = outs[0] == outs[1] and outs[2] == outs[3] == outs[4] and outs[2] != outs[1]
    check(f"S2MAX reproduced by the 9-input corner network under map4 gate8={GATE8} floornu=1 floorw={FLOORW} "
          "(converged solves); floornu=0 writes the same output file as no key, floorw=0 and a window over the "
          "domain as floornu=1 alone", good and same,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res)
          + f" (tolerance 1e-12, same steps); the key variants: {'identical' if same else 'DIFFERENT'}")
    # 13g. floordu: the unit is the velocity range of the window, min(1, lam (max u - min u)) over the cells at the
    # faces within W faces of the face (two gases at 0.2 and 1: lam 0.8 within W faces of a jump, nothing elsewhere;
    # periodic: the second jump sits at face 0 = face N). The unit is computed here from the initial velocities
    u_two = np.where(np.arange(N) < N // 2, 0.2, 1.0)
    res, good = [], True
    for bc in (None, "periodic"):
        per = bc == "periodic"
        lo, hi = two_speeds(-1.0, ["map4=1"], bc=bc), two_speeds(1.0, ["map4=1"], bc=bc)
        lam_two = float(lo[:, 1].max())      # x0 of the fast gas: lam |u| with |u| = 1
        uL = np.concatenate([[u_two[-1] if per else u_two[0]], u_two])
        uR = np.concatenate([u_two, [u_two[0] if per else u_two[-1]]])
        fhi, flo = np.maximum(uL, uR), np.minimum(uL, uR)
        for W in (1, 3, FLOORW_DU, 40, 0):
            unit = np.empty(N + 1)
            for f in range(N + 1):
                if W == 0 or ((2 * W + 1 >= N) if per else (W >= N)):
                    g = list(range(N + 1))
                elif per:
                    g = [(f + k) % N for k in range(-W, W + 1)]
                else:
                    g = list(range(max(0, f - W), min(N, f + W) + 1))
                unit[f] = min(1.0, lam_two * (max(fhi[i] for i in g) - min(flo[i] for i in g)))
            err, differs = 0.0, False
            for z0 in (-0.5, 0.0, 0.5, 1.0):
                D = two_speeds(z0, ["map4=1", "floornu=1", "floordu=1"] + ([f"floorw={W}"] if W else []), bc=bc)
                Dx = two_speeds(z0, ["map4=1", "floornu=1"] + ([f"floorw={W}"] if W else []), bc=bc)
                assert np.array_equal(D[:, 1], lo[:, 1]) and np.all(D[:, 9] == z0)
                want = np.minimum(hi[:, 12], np.maximum(lo[:, 12], unit * float(mu4(z0))))
                err = max(err, float(np.max(np.abs(D[:, 12] - want))))
                differs |= bool(np.any(D[:, 12] != Dx[:, 12]))
            n_unit, n_none = int(np.sum(unit > 0.0)), int(np.sum(unit == 0.0))
            whole = W == 0 or ((2 * W + 1 >= N) if per else (W >= N))
            n_want = (N + 1 if whole else 2 * (2 * W + 1) + 1 if per
                      else min(N, N // 2 + W) - max(0, N // 2 - W) + 1)   # the faces within W of a jump
            good &= bool(err < 1e-15 and differs and n_unit == n_want and n_unit + n_none == N + 1
                         and abs(float(unit.max()) - 0.8 * lam_two) < 1e-15
                         and (not per or (unit[0] == unit[N] and D[0, 12] == D[N, 12])))
            res.append(f"{bc or 'transmissive'} W={W}: {n_unit} faces with the unit {float(unit.max()):.3f}, {n_none} "
                       f"with none, max |mu - formula| = {err:.1e}")
    check("floordu: mu = min(mu_top, max(mu_lo, nuw MU4(a))), nuw the velocity range within floorw faces",
          good, f"rp N={N}, u = 0.2 | 1, one step, 4 levels: " + "; ".join(res)
          + " (W = 0 and a window that covers the domain: the range of all faces; differs from the unit of the "
          "largest x0 in every case)")
    # 13h. floordu on a gas that moves as a whole: the level does nothing (the contact of 13d: the states are those
    # of the same network with its level at -1 bit for bit; with the largest x0 as the unit they are not), and a
    # constant level on sod does not gain dissipation as the step shrinks
    mdu = ["map4=1", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"]

    def contact_state(z0, keys, cfl):
        netio.save(cfn, const_net9(z0, 0.0))
        d = S.run("rp", Nc, "ldo", ["dose=net", f"weights={cfn}"] + keys + host4
                  + ["rL=1.0", "uL=1.0", "pL=1.0", "rR=0.5", "uR=1.0", "pR=1.0", "x0=0.3", f"T={Tc!r}", f"cfl={cfl!r}"],
                  "v13_contact_du")
        return d
    res, good = [], True
    for cfl in (0.4, 0.025):
        front = contact_state(-1.0, mdu, cfl)
        n_same = 0
        for z0 in (0.0, 0.5, 1.0):
            d = contact_state(z0, mdu, cfl)
            n_same += int(all(np.array_equal(d[k], front[k]) for k in ("rho", "u", "p")) and d["steps"] == front["steps"])
        dx0 = contact_state(0.5, ["map4=1", "floornu=1", f"floorw={FLOORW_DU}"], cfl)
        other = not np.array_equal(dx0["rho"], front["rho"])
        good &= bool(n_same == 3 and other)
        res.append(f"cfl {cfl:g}: {n_same} of 3 levels give the states of the level -1 bit for bit (the unit of the "
                   f"largest x0 at level 0.5: {'different' if other else 'THE SAME'})")
    xs = (np.arange(Nc) + 0.5) / Nc
    S.ucfg.EPS = 1.0
    ref_sod = S.exact_riemann.solve(xs, 0.2, 0.5, (1.0, 0.0, 1.0), (0.125, 0.0, 0.1))[0]

    def sod_err(dose, cfl):
        d = S.run("sod", Nc, "ldo", dose + host4 + [f"cfl={cfl!r}"], "v13_sod_du")
        return float(np.mean(np.abs(d["rho"] - ref_sod)))
    netio.save(cfn, const_net9(0.5, 0.0))
    net = ["dose=net", f"weights={cfn}"]
    r = {}
    for cfl in (0.025, 0.00625):
        e0 = sod_err(["dose=lw", "s2=0.75"], cfl)
        r[cfl] = (sod_err(net + mdu, cfl) / e0, sod_err(net + ["map4=1"], cfl) / e0)
    g_du, g_step = r[0.00625][0] / r[0.025][0], r[0.00625][1] / r[0.025][1]
    good &= bool(g_du < 1.05 and r[0.00625][0] < 1.05 and g_step > 1.2)
    check(f"floordu floorw={FLOORW_DU}: no floor on a contact in uniform flow; a constant level on sod as the step "
          "shrinks", good,
          f"contact N={Nc}, {cells:g} cells crossed, constant levels 0, 0.5, 1: " + "; ".join(res)
          + f"; sod N={Nc}, constant level 0.5, L1(rho) / S2MAX at cfl 0.025 -> 0.00625: floordu {r[0.025][0]:.3f} -> "
          f"{r[0.00625][0]:.3f} (x{g_du:.3f}; required < 1.05 and below 1.05), per step {r[0.025][1]:.2f} -> "
          f"{r[0.00625][1]:.2f} (x{g_step:.2f}; required > 1.2)")
    # 13i. floordu is local with the window (the slower wave of the blast, as 13d'), not with the range of all faces
    netio.save(cfn, const_net9(0.5, 0.0))
    rat, rel = {}, {}
    et = part("rp", ["dose=lw", "s2=0.75"], tube)[0]
    for lab, keys in (("window", mdu), ("all faces", ["map4=1", "floornu=1", "floordu=1"])):
        net = ["dose=net", f"weights={cfn}"] + keys
        e_in, e_alone = part("blast", net, [f"T={Tb!r}"])[0], part("rp", net, tube)[0]
        rat[lab], rel[lab] = e_in / e_alone, e_in / eb
    check(f"floordu floorw={FLOORW_DU}: the floor is local (the slower wave of the blast, in the blast and alone)",
          abs(rat["window"] - 1.0) < 0.02 and rat["all faces"] > 1.5 and rel["window"] < 1.05,
          f"blast N={Nb}, T={Tb:g}, constant level 0.5, L1(rho) on 0.6 < x < 1, in the blast / alone: window "
          f"{rat['window']:.4f} (required within 2 % of 1), range of all faces {rat['all faces']:.3f} (required > 1.5); "
          f"in the blast relative to S2MAX: window {rel['window']:.3f} (required < 1.05), all faces "
          f"{rel['all faces']:.3f}")
    # 13j. floordu: S2MAX reproduced by the corner network; floordu=0 is no key; the bounds of 11a
    round4_bounds(check, nets9, mdu[:1] + [f"gate8={GATE8}"] + mdu[1:], "v13du")
    res, good = [], True
    for test, N_, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"])):
        keys = host4 + extra + CONVERGED + [f"grestart={N_ + 8}"]
        ref = run_pos(test, N_, ["dose=lw", "s2=0.75"] + keys, "v13_s2max")
        d = run_pos(test, N_, ["dose=net", f"weights={corner9}", "map4=1", f"gate8={GATE8}"] + mdu[1:] + keys, "v13_corner_du")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        rr = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= rr <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {rr:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    outs = []
    for j, keys in enumerate((["map4=1", "floornu=1", f"floorw={FLOORW_DU}"],
                              ["map4=1", "floornu=1", f"floorw={FLOORW_DU}", "floordu=0"],
                              ["map4=1", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"])):
        fnj = os.path.join(S.RUNS, f"v13_samedu{j}.bin")
        subprocess.run([S.BIN, "sod", "100", "ldo", "dose=net", w, *keys, *host4, f"out={fnj}"], check=True,
                       capture_output=True)
        outs.append(open(fnj, "rb").read())
    same = outs[0] == outs[1] and outs[2] != outs[1]
    check(f"S2MAX reproduced by the 9-input corner network under map4 gate8={GATE8} floornu=1 floorw={FLOORW_DU} "
          "floordu=1 (converged solves); floordu=0 writes the same output file as no key", good and same,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res)
          + f" (tolerance 1e-12, same steps); the key variants: {'as expected' if same else 'WRONG'}")
    # 13f. refused configurations
    refused = (   # keys, the key whose removal makes the configuration valid, expected message (stderr), exit status
        (["dose=net", w, "map4=1", "floordu=1"] + S.FIX2, "floordu=1", "floordu is the unit of floornu", 2),
        (["dose=net", w, "map4=1", "floornu=0", "floordu=1"] + S.FIX2, "floordu=1", "floordu is the unit of floornu", 2),
        (["dose=lw", "floordu=1"] + S.FIX2, "floordu=1", "floordu is the unit of floornu", 2),
        (["dose=net", w, "floornu=1"] + S.FIX2, "floornu=1", "floornu scales the floor of map4", 2),
        (["dose=net", w, "map2=1", "floornu=1"] + S.FIX2, "floornu=1", "floornu scales the floor of map4", 2),
        (["dose=net", w, "map3=1", "floornu=1"] + S.FIX2, "floornu=1", "floornu scales the floor of map4", 2),
        (["dose=lw", "floornu=1"] + S.FIX2, "floornu=1", "floornu scales the floor of map4", 2),
        (["dose=net", w, "map4=1", "floorw=8"] + S.FIX2, "floorw=8", "floorw is the window of floornu", 2),
        (["dose=net", w, "map4=1", "floornu=1", "floorw=-1"] + S.FIX2, "floorw=-1", "floorw must be an integer", 2),
        (["dose=net", w, "map4=1", "floornu=1", "floorw=2.5"] + S.FIX2, "floorw=2.5", "floorw must be an integer", 2),
        (["dose=net", w, "map4=1", "floornu=1", "floorw=x"] + S.FIX2, "floorw=x", "bad value floorw=x", 2))
    good, res = run_refused(refused, w, tag="v13_ref")
    check("round 4 (floornu): refused configurations exit with status 2 (the valid variant runs)", good, " ".join(res))


# ------------------------------------------------------------------------------------------------------------------
# round 5: the monotonicity feature x9 (learned/SPEC.md, sections 2 and 17)
# ------------------------------------------------------------------------------------------------------------------
X9_W = 8            # ldo1d::kX9Window


def spec_x9(rho, periodic):
    """x9 of SPEC section 2 at every face, written independently of the C++: for the face f the cells f-9..f+8
    (periodic: modulo N; else the boundary cell repeated), the modulus of the net change of the density over them
    divided by its total variation plus 1e-6 of the mean density at the face, at most 1."""
    n = len(rho)
    out = np.zeros(n + 1)
    for f in range(n + 1):
        idx = [(c % n) if periodic else min(max(c, 0), n - 1) for c in range(f - X9_W - 1, f + X9_W + 1)]
        w = np.maximum(rho[idx], RHO_MIN)
        tv = float(np.sum(np.abs(np.diff(w))))
        out[f] = min(1.0, abs(w[-1] - w[0]) / (tv + 1e-6 * 0.5 * (w[X9_W] + w[X9_W + 1])))
    return out


def check_round5(check):
    """Check 14 (learned/SPEC.md, sections 2 and 17) on the round-4 host S.FIX2 + fctrelax=0.25, with the keys of the
    round-4 networks."""
    host4 = S.FIX2 + RELAX
    m5 = ["map4=1", f"gate8={GATE8}", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"]
    nets10 = []
    for seed in (1, 2):
        fn = os.path.join(S.BUILD, f"net_random10_{seed}.txt")
        netio.save(fn, netio.init_random(sizes=netio.SIZES10, seed=seed))
        nets10.append(fn)
    w = f"weights={nets10[0]}"
    # 14a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets10, m5, "v14", n_in=10)
    # 14b. the dump: x9 of an initial state (one step of length T1); 17 fields per face with a 10-input network
    T1 = 1e-7

    def x9_initial(test, N, extra=()):
        d0 = S.run(test, N, "ldo", ["dose=host", "T=0", *extra], "v14_f0")   # the initial state, no step
        fn = os.path.join(S.RUNS, "v14_f1.dump")
        S.run(test, N, "ldo", ["dose=net", w] + m5 + host4 + [f"T={T1}", f"dump={fn}", *extra], "v14_f1")
        raw = np.fromfile(fn)
        n = len(d0["rho"])                                                   # (2 N cells for blast)
        if raw.size != (n + 1) * (NREC + 2):
            return d0, None
        return d0, raw.reshape(n + 1, NREC + 2)

    for test, N, per in (("colliding", 400, True), ("blast", 100, True), ("toromod", 200, False),
                         ("rpcontact", 100, False), ("smooth", 100, True), ("lax", 100, False)):
        d0, D = x9_initial(test, N)
        x9 = spec_x9(d0["rho"], per)
        err = float(np.max(np.abs(D[:, NREC + 1] - x9))) if D is not None else np.inf
        err8 = float(np.max(np.abs(D[:, NREC] - spec_x8(d0["rho"], per)))) if D is not None else np.inf
        check(f"dump x9 = numpy SPEC section 2: {test} N={N}", D is not None and err < 1e-12 and err8 < 1e-12,
              f"max|dx9| = {err:.1e} (x8: {err8:.1e}); x9 in [{x9.min():.3f}, {x9.max():.3f}], "
              f"{int(np.sum(x9 > 0))} of {len(x9)} faces > 0")
    res, good = [], True
    for test, N in (("sod", 100), ("rpcontact", 100), ("sod", 37)):   # a single jump between two constant states
        d0, D = x9_initial(test, N)
        rho = d0["rho"]
        J = int(np.flatnonzero(np.diff(rho) != 0.0)[0]) + 1            # the face of the jump
        one = np.flatnonzero(np.diff(rho) != 0.0).size == 1
        jump = abs(rho[J] - rho[J - 1])
        f = np.arange(len(rho) + 1)
        rf = 0.5 * (rho[np.clip(f - 1, 0, len(rho) - 1)] + rho[np.clip(f, 0, len(rho) - 1)])
        want = np.where(np.abs(f - J) <= X9_W, jump / (jump + 1e-6 * rf), 0.0)
        err = float(np.max(np.abs(D[:, NREC + 1] - want))) if D is not None else np.inf
        good &= one and D is not None and err < 1e-15 and int(np.sum(D[:, NREC + 1] > 0)) == 2 * X9_W + 1
        res.append(f"{test} N={N}: jump at face {J}, max|x9 - J/(J + 1e-6 rho_f)| = {err:.1e}, "
                   f"{int(np.sum(D[:, NREC + 1] > 0)) if D is not None else '?'} faces > 0, min there "
                   f"{float(D[np.abs(f - J) <= X9_W, NREC + 1].min()) if D is not None else float('nan'):.7f}")
    check(f"x9 on a single jump: J / (J + 1e-6 rho_f) at the {2 * X9_W + 1} faces within {X9_W} of it, 0 elsewhere",
          good, "; ".join(res))
    res, good = [], True
    for N, k, resolved in ((200, 1, True), (400, 2, True), (64, 8, False), (96, 16, False)):
        d0, D = x9_initial("wave", N, (f"k={k}", "amp=0.3"))
        x9 = D[:, NREC + 1] if D is not None else np.full(N + 1, np.nan)
        if resolved:   # extrema on the faces 0, N / (2 k), ...: the window of a face holds one iff it is within 7 faces
            f = np.arange(N + 1)
            dist = np.min(np.abs(f[:, None] - (np.arange(2 * k + 1) * (N // (2 * k)))[None, :]), axis=1)
            ok_ = bool(np.all(x9[dist >= X9_W] > 0.9999) and np.all(x9[dist < X9_W] < 0.999))
            res.append(f"N={N} k={k} ({N // k} cells per wavelength): x9 > 0.9999 at the {int(np.sum(dist >= X9_W))} "
                       f"faces {X9_W} or more faces from an extremum (min {x9[dist >= X9_W].min():.6f}), < 0.999 at "
                       f"the other {int(np.sum(dist < X9_W))} (max {x9[dist < X9_W].max():.4f})")
        else:
            ok_ = bool(np.all(x9 < 0.2))
            res.append(f"N={N} k={k} ({N // k} cells per wavelength): x9 <= {x9.max():.4f}")
        good &= ok_
    check("x9 on single Fourier modes: 1 on the monotone flanks of a resolved wave, small on an unresolved one", good,
          "; ".join(res))
    # 14c. the dump: (a, s2) of the last step of full runs = netio.forward on x0..x9, the gate and the mapping
    for fn in nets10:
        layers = netio.load(fn)
        for test, N in (("smooth", 200), ("colliding", 1000), ("sod", 400)):
            dfn = os.path.join(S.RUNS, "v14_net.dump")
            d = S.run(test, N, "ldo", ["dose=net", f"weights={fn}"] + m5 + host4 + [f"dump={dfn}"], "v14_net")
            D = np.fromfile(dfn).reshape(-1, NREC + 2)
            a, s2, g8 = spec_mapping4(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 2]], axis=1), layers, GATE8)
            ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
            x9 = D[:, NREC + 1]
            check(f"dump (a, s2) = netio.forward on x0..x9 + gate + map4: {test} {os.path.basename(fn)}",
                  ea < 1e-13 and es < 1e-13 and x9.min() >= 0.0 and x9.max() <= 1.0,
                  f"max|da|={ea:.1e} max|ds2|={es:.1e} a in [{D[:, 9].min():+.2f}, {D[:, 9].max():+.2f}] s2 in "
                  f"[{D[:, 10].min():+.2f}, {D[:, 10].max():+.2f}]; x9 in [{x9.min():.3f}, {x9.max():.3f}], > 0.99 on "
                  f"{int(np.sum(x9 > 0.99))} of {len(x9)} faces; gate open on {int(np.sum(g8 == 1.0))}; "
                  f"viol_joint={d['viol_joint']:.1e}")
    # 14d. S2MAX reproduced by the 10-input corner network
    corner10 = os.path.join(S.BUILD, "net_corner10.txt")
    netio.save(corner10, netio.init_lw10(out_bias=(-1.0, 0.0), out_gain=0.0))
    res, good = [], True
    for test, N_, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"])):
        keys = host4 + extra + CONVERGED + [f"grestart={N_ + 8}"]
        ref = run_pos(test, N_, ["dose=lw", "s2=0.75"] + keys, "v14_s2max")
        d = run_pos(test, N_, ["dose=net", f"weights={corner10}"] + m5 + keys, "v14_corner")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        rr = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= rr <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {rr:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    check(f"S2MAX reproduced by the 10-input corner network under {' '.join(m5)} (converged solves)", good,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res) + " (tolerance 1e-12, same steps)")
    # 14e. a 9-input network widened with a row of zeros for x9: the output file of the 9-input network
    net9 = random_nets9()[0]
    wide = os.path.join(S.BUILD, "net_random9_wide10.txt")
    netio.save(wide, netio.widen(netio.load(net9), 10))
    res, good = [], True
    for test, N_ in (("sod", 100), ("smooth", 100), ("colliding", 400)):
        outs = []
        for j, fn in enumerate((net9, wide)):
            fnj = os.path.join(S.RUNS, f"v14_wide{j}.bin")
            subprocess.run([S.BIN, test, str(N_), "ldo", "dose=net", f"weights={fn}", *m5, *host4, f"out={fnj}"],
                           check=True, capture_output=True)
            outs.append(open(fnj, "rb").read())
        good &= outs[0] == outs[1]
        res.append(f"{test} N={N_}: {'the same file' if outs[0] == outs[1] else 'DIFFERENT'}")
    check("a 9-input network with a row of zeros for x9 (netio.widen) writes the 9-input network's output file", good,
          "; ".join(res))
    # 14f. refused: a network with 11 inputs
    net11 = os.path.join(S.BUILD, "net_random11.txt")
    netio.save(net11, netio.init_random(sizes=(11, 32, 32, 2), seed=1))
    refused = ((["dose=net", f"weights={net11}"] + m5 + S.FIX2, f"weights={net11}",
                "the network must have 8, 9, 10 or 12 inputs", 1),)
    good, res = run_refused(refused, w, {f"weights={net11}": "11 inputs"}, tag="v14_ref")
    check("round 5: an 11-input network is refused with status 1 (the 10-input network runs)", good, " ".join(res))


# ------------------------------------------------------------------------------------------------------------------
# round 6: the front features x10, x11 (learned/SPEC.md, sections 2 and 18)
# ------------------------------------------------------------------------------------------------------------------
X10_LO, X10_SLOPE, X10_FLOW = 0.8, 10.0, 100.0   # ldo1d::kX10Lo, kX10Slope, kX10Flow


def spec_front(rho, u, lam, x4, x5, periodic):
    """The front mask m and x10, x11 of SPEC section 2 at every face, written independently of the C++: with x9
    (spec_x9) and the velocity range over the cells f-9..f+8 (periodic: modulo N; else the boundary cell repeated),
    m = clamp(10 (x9 - 0.8), 0, 1) clamp(1 - 100 lam (max u - min u), 0, 1), x10 = m (1 - x5), x11 = m (1 - x4)."""
    n = len(rho)
    x9 = spec_x9(rho, periodic)
    m = np.zeros(n + 1)
    for f in range(n + 1):
        idx = [(c % n) if periodic else min(max(c, 0), n - 1) for c in range(f - X9_W - 1, f + X9_W + 1)]
        du = float(u[idx].max() - u[idx].min())
        m[f] = (min(1.0, max(0.0, X10_SLOPE * (x9[f] - X10_LO)))
                * min(1.0, max(0.0, 1.0 - X10_FLOW * (lam * du))))
    return m, m * (1.0 - x5), m * (1.0 - x4)


def check_round6(check):
    """Check 15 (learned/SPEC.md, sections 2 and 18) on the round-4 host S.FIX2 + fctrelax=0.25, with the keys of the
    round-4 networks."""
    host4 = S.FIX2 + RELAX
    m5 = ["map4=1", f"gate8={GATE8}", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"]
    nets12 = []
    for seed in (1, 2):
        fn = os.path.join(S.BUILD, f"net_random12_{seed}.txt")
        netio.save(fn, netio.init_random(sizes=netio.SIZES12, seed=seed))
        nets12.append(fn)
    w = f"weights={nets12[0]}"
    # 15a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets12, m5, "v15", n_in=12)
    # 15b. the dump: x10, x11 of an initial state. One step of length T = lam dx from the initial data (startup=0: a
    # step of the operator; cfl=0.9 puts the step of the cfl rule above T, so the step has that lam); 19 fields per
    # face
    def front_initial(test, N, lam, extra=()):
        d0 = S.run(test, N, "ldo", ["dose=host", "T=0", *extra], "v15_f0")   # the initial state, no step
        n = len(d0["rho"])
        dx = float(d0["x"][1] - d0["x"][0])
        fn = os.path.join(S.RUNS, "v15_f1.dump")
        d1 = S.run(test, N, "ldo", ["dose=net", w] + m5 + host4 + ["startup=0", "cfl=0.9", f"T={lam * dx!r}",
                                                                  f"dump={fn}", *extra], "v15_f1")
        raw = np.fromfile(fn)
        if raw.size != (n + 1) * (NREC + 4) or d1["steps"] != 1:
            return d0, None, dx
        return d0, raw.reshape(n + 1, NREC + 4), dx

    rp = lambda uL, uR: ("rL=1", f"uL={uL}", "pL=1", "rR=0.5", f"uR={uR}", "pR=1", "T=1")   # (T is replaced below)
    cases = (("wave", 200, 0.4, ("k=1", "amp=0.3"), True, "a resolved density wave in a uniform flow"),
             ("wave", 64, 0.7, ("k=2", "amp=0.3"), True, "32 cells per wavelength"),
             ("sod", 100, 0.3, (), False, "a jump at rest"),
             ("contact", 100, 0.5, (), False, "the contact of the suite"),
             ("rp", 100, 0.5, rp(0.3, 0.304), False, "a density jump, lam du = 0.002"),
             ("rp", 100, 0.5, rp(0.3, 0.31), False, "a density jump, lam du = 0.005"),
             ("rp", 100, 0.5, rp(0.3, 0.35), False, "a density jump, lam du = 0.025"),
             ("lax", 100, 0.2, (), False, "a jump with a velocity jump"),
             ("blast", 100, 0.01, (), True, "two pressure jumps at rest"))
    seen = dict(partial=0, open=0, closed=0)
    for test, N, lam, extra, per, what in cases:
        extra = tuple(k for k in extra if not k.startswith("T="))
        d0, D, dx = front_initial(test, N, lam, extra)
        if D is None:
            check(f"dump x10, x11 = numpy SPEC section 2: {test} N={N} lam={lam}", False, "no one-step dump of 19 fields")
            continue
        rho, u, p = d0["rho"], d0["u"], d0["p"]
        eps = 1.0
        lam_run = float(np.max(D[:, 14]) / np.max(np.abs(u))) if np.max(np.abs(u)) > 0 else lam   # nu / smax
        xs, _ = spec_features(rho, rho * u, p / (G - 1.0) + eps * 0.5 * rho * u * u, eps, lam_run, per)
        m, x10, x11 = spec_front(rho, u, lam_run, xs[:, 4], xs[:, 5], per)
        err = float(max(np.max(np.abs(D[:, NREC + 2] - x10)), np.max(np.abs(D[:, NREC + 3] - x11))))
        e45 = float(max(np.max(np.abs(D[:, 5] - xs[:, 4])), np.max(np.abs(D[:, 6] - xs[:, 5]))))
        seen["partial"] += int(np.sum((m > 0.0) & (m < 1.0)))
        seen["open"] += int(np.sum(m == 1.0))
        seen["closed"] += int(np.sum(m == 0.0))
        check(f"dump x10, x11 = numpy SPEC section 2: {test} N={N} lam={lam} ({what})",
              err < 1e-12 and e45 < 1e-12 and abs(lam_run - lam) < 1e-9 * lam,
              f"max|dx10, dx11| = {err:.1e} (x4, x5: {e45:.1e}); mask 1 on {int(np.sum(m == 1.0))} faces, in (0, 1) "
              f"on {int(np.sum((m > 0.0) & (m < 1.0)))}, 0 on {int(np.sum(m == 0.0))} of {len(m)}; x10 in "
              f"[{D[:, NREC + 2].min():.3f}, {D[:, NREC + 2].max():.3f}], x11 in [{D[:, NREC + 3].min():.3f}, "
              f"{D[:, NREC + 3].max():.3f}]")
    check("the cases of 15b hold faces with the mask open, partly open and closed",
          min(seen.values()) > 0, f"faces with m = 1: {seen['open']}, 0 < m < 1: {seen['partial']}, m = 0: "
                                  f"{seen['closed']}")
    # a single density jump between two constant states that move together: x9 = J / (J + t) within 8 faces, m = its
    # ramp (1 to round-off of 1e-6); the smoothness of the density is 0 at the jump face (flat on both sides) and at
    # its two neighbours' flat sides, so x10 = x11 = m at the jump, and 0 beyond the window
    res, good = [], True
    for test, N, lam, extra in (("sod", 100, 0.3, ()), ("rp", 64, 0.5, rp(0.3, 0.3)[:-1])):
        d0, D, dx = front_initial(test, N, lam, extra)
        rho = d0["rho"]
        J = int(np.flatnonzero(np.diff(rho) != 0.0)[0]) + 1
        f = np.arange(len(rho) + 1)
        x10, x11 = (D[:, NREC + 2], D[:, NREC + 3]) if D is not None else (np.full(len(f), np.nan),) * 2
        inside = np.abs(f - J) <= X9_W
        ok_ = (D is not None and abs(x10[J] - 1.0) < 1e-5 and abs(x11[J] - 1.0) < 1e-5
               and bool(np.all(x10[~inside] == 0.0)) and bool(np.all(x11[~inside] == 0.0))
               and bool(np.all(x10[inside] > 0.99)) and bool(np.all(x11[inside] > 0.99)))
        good &= ok_
        res.append(f"{test} N={N}: jump at face {J}: x10 = {x10[J]:.7f}, x11 = {x11[J]:.7f} there, both > 0.99 at the "
                   f"{int(inside.sum())} faces within {X9_W} of it (min {min(x10[inside].min(), x11[inside].min()):.6f}; "
                   f"the density is flat on one side or both), 0 at the other {int((~inside).sum())}")
    check("x10, x11 on a single jump in a gas that moves as a whole: 1 within 8 faces of it, 0 elsewhere", good,
          "; ".join(res))
    # 15c. the dump: (a, s2) of the last step of full runs = netio.forward on x0..x11, the gate and the mapping
    for fn in nets12:
        layers = netio.load(fn)
        for test, N in (("smooth", 200), ("contact", 200), ("sod", 400), ("lax", 200)):
            dfn = os.path.join(S.RUNS, "v15_net.dump")
            d = S.run(test, N, "ldo", ["dose=net", f"weights={fn}"] + m5 + host4 + [f"dump={dfn}"], "v15_net")
            D = np.fromfile(dfn).reshape(-1, NREC + 4)
            a, s2, g8 = spec_mapping4(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 4]], axis=1), layers, GATE8)
            ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
            x10, x11 = D[:, NREC + 2], D[:, NREC + 3]
            nz = int(np.sum((x10 != 0.0) | (x11 != 0.0)))
            check(f"dump (a, s2) = netio.forward on x0..x11 + gate + map4: {test} {os.path.basename(fn)}",
                  ea < 1e-13 and es < 1e-13 and min(x10.min(), x11.min()) >= 0.0 and max(x10.max(), x11.max()) <= 2.0,
                  f"max|da|={ea:.1e} max|ds2|={es:.1e}; x10 in [{x10.min():.3f}, {x10.max():.3f}], x11 in "
                  f"[{x11.min():.3f}, {x11.max():.3f}], nonzero on {nz} of {len(x10)} faces; gate open on "
                  f"{int(np.sum(g8 == 1.0))}; viol_joint={d['viol_joint']:.1e}")
    # 15d. S2MAX reproduced by the 12-input corner network
    corner12 = os.path.join(S.BUILD, "net_corner12.txt")
    netio.save(corner12, netio.init_lw12(out_bias=(-1.0, 0.0), out_gain=0.0))
    res, good = [], True
    for test, N_, extra in (("sod", 400, []), ("smooth", 100, ["cfl=0.4"]), ("contact", 200, [])):
        keys = host4 + extra + CONVERGED + [f"grestart={N_ + 8}"]
        ref = run_pos(test, N_, ["dose=lw", "s2=0.75"] + keys, "v15_s2max")
        d = run_pos(test, N_, ["dose=net", f"weights={corner12}"] + m5 + keys, "v15_corner")
        A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
        rr = float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
        good &= rr <= 1e-12 and d["steps"] == ref["steps"]
        res.append(f"{' '.join([test] + extra)} {rr:.1e}" + ("" if d["steps"] == ref["steps"] else " (steps differ)"))
    check(f"S2MAX reproduced by the 12-input corner network under {' '.join(m5)} (converged solves)", good,
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX|: " + "; ".join(res) + " (tolerance 1e-12, same steps)")
    # 15e. a 10-input network widened with two rows of zeros for x10, x11: the output file of the 10-input network
    net10 = os.path.join(S.BUILD, "net_random10_1.txt")
    netio.save(net10, netio.init_random(sizes=netio.SIZES10, seed=1))
    wide = os.path.join(S.BUILD, "net_random10_wide12.txt")
    netio.save(wide, netio.widen(netio.load(net10), 12))
    res, good = [], True
    for test, N_ in (("sod", 100), ("contact", 200), ("smooth", 100), ("colliding", 400)):
        outs = []
        for j, fn in enumerate((net10, wide)):
            fnj = os.path.join(S.RUNS, f"v15_wide{j}.bin")
            subprocess.run([S.BIN, test, str(N_), "ldo", "dose=net", f"weights={fn}", *m5, *host4, f"out={fnj}"],
                           check=True, capture_output=True)
            outs.append(open(fnj, "rb").read())
        good &= outs[0] == outs[1]
        res.append(f"{test} N={N_}: {'the same file' if outs[0] == outs[1] else 'DIFFERENT'}")
    check("a 10-input network with two rows of zeros for x10, x11 (netio.widen) writes the 10-input network's output "
          "file", good, "; ".join(res))
    # 15f. refused: networks with 11 and 13 inputs
    refused = []
    for n in (11, 13):
        fn = os.path.join(S.BUILD, f"net_random{n}.txt")
        netio.save(fn, netio.init_random(sizes=(n, 32, 32, 2), seed=1))
        refused.append((["dose=net", f"weights={fn}"] + m5 + S.FIX2, f"weights={fn}",
                        "the network must have 8, 9, 10 or 12 inputs", 1))
    good, res = run_refused(refused, w, {r[1]: f"{n} inputs" for r, n in zip(refused, (11, 13))}, tag="v15_ref")
    check("round 6: networks with 11 and 13 inputs are refused with status 1 (the 12-input network runs)", good,
          " ".join(res))


# ------------------------------------------------------------------------------------------------------------------
# round 7: the gate on the window mean of x8 (gate8win) and its dead zone (gate8lo) (learned/SPEC.md, section 19)
# ------------------------------------------------------------------------------------------------------------------
GATE8WIN = 8        # the window of the round-7 networks, in faces (train.py --gate8win; train.GATE8WIN7)
GATE8LO = 0.2       # a dead zone of the gate (train.py --gate8lo; off in round 7)
ROUND6_NET = os.path.join(S.ROOT, "learned", "weights", "round6", "r6ds2_it250.txt")   # the final network of seed 2


def window_mean(x8, W, periodic):
    """SPEC section 19, face by face: the mean of x8 over the faces within W faces of each face f = 0..N (periodic:
    face indices modulo N; otherwise the faces of the domain), with an exact sum."""
    N = len(x8) - 1
    out = np.empty(N + 1)
    for f in range(N + 1):
        vals = ([x8[(f + k) % N] for k in range(-W, W + 1)] if periodic
                else [x8[f + k] for k in range(-W, W + 1) if 0 <= f + k <= N])
        out[f] = math.fsum(vals) / len(vals)
    return out


def check_round7(check):
    """Check 16 (learned/SPEC.md, section 19) on the round-4 host S.FIX2 + fctrelax=0.25, with the keys of the
    round-4 networks, the window of the gate and its dead zone."""
    host4 = S.FIX2 + RELAX
    m5 = ["map4=1", f"gate8={GATE8}", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"]
    m7 = m5[:2] + [f"gate8win={GATE8WIN}"] + m5[2:]
    m7lo = m5[:2] + [f"gate8lo={GATE8LO}"] + m5[2:]
    m7wl = m5[:2] + ["gate8win=4", f"gate8lo={GATE8LO}"] + m5[2:]
    nets12 = [os.path.join(S.BUILD, f"net_random12_{seed}.txt") for seed in (1, 2)]
    for seed, fn in zip((1, 2), nets12):   # (the networks of check 15)
        netio.save(fn, netio.init_random(sizes=netio.SIZES12, seed=seed))
    w = f"weights={nets12[0]}"
    # 16a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets12, m7, "v16", n_in=12, rnd=7)
    # 16b. the dump: (a, s2) of the last step of full runs = netio.forward on x0..x11, the gate on the window mean of
    # x8 (with the dead zone) and the mapping; the corner bit for bit where the gate is closed
    periodic_tests = {"smooth"}   # (contact, sod and lax are Riemann problems: transmissive)
    for mk, W, LO, name in ((m7, GATE8WIN, 0.0, f"gate8win={GATE8WIN}"), (m7lo, 0, GATE8LO, f"gate8lo={GATE8LO}"),
                            (m7wl, 4, GATE8LO, f"gate8win=4 gate8lo={GATE8LO}")):
        for fn in nets12:
            layers = netio.load(fn)
            for test, N in (("smooth", 200), ("contact", 200), ("sod", 400), ("lax", 200)):
                dfn = os.path.join(S.RUNS, "v16_net.dump")
                d = S.run(test, N, "ldo", ["dose=net", f"weights={fn}"] + mk + host4 + [f"dump={dfn}"], "v16_net")
                D = np.fromfile(dfn).reshape(-1, NREC + 4)
                x8 = D[:, NREC]
                per = test in periodic_tests
                xg = window_mean(x8, W, per) if W > 0 else x8
                a, s2, g8 = spec_mapping4(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 4]], axis=1), layers, GATE8, LO,
                                          xg)
                ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
                closed = (xg == 0.0) | (xg <= LO - 1e-12)      # (strictly inside the dead zone: no knife edge)
                corner = bool(np.all(D[closed, 9] == -1.0)
                              and np.all(D[closed, 10] == 0.75 * (1.0 - D[closed, 1] * D[closed, 1])))
                n_part, n_open = int(np.sum((g8 > 0.0) & (g8 < 1.0))), int(np.sum(g8 == 1.0))
                step = float(np.max(np.abs(np.diff(xg))))
                bound = (1.0 / (2 * W + 1) if per else 1.0 / (W + 2)) if W > 0 else 1.0
                moved = int(np.sum(np.abs(np.minimum(1.0, xg / GATE8) - np.minimum(1.0, x8 / GATE8)) > 0.05))
                check(f"dump (a, s2) = netio.forward on x0..x11 + gate ({name}) + map4: {test} "
                      f"{os.path.basename(fn)}",
                      ea < 1e-13 and es < 1e-13 and corner and bool(np.all(g8[closed] == 0.0))
                      and (int(closed.sum()) > 0 or test == "smooth") and n_open > 0
                      and (n_part > 0 or (test == "contact" and W == 0)) and step <= bound + 1e-14
                      and (W == 0 or moved > 0),
                      f"max|da|={ea:.1e} max|ds2|={es:.1e}; gate closed on {int(closed.sum())} of {len(x8)} faces "
                      f"({int(np.sum(closed & (xg > 0.0)))} of them with a nonzero argument): the corner bit for bit: "
                      f"{corner}; partly open on {n_part}, open on {n_open}; the window moves the gate by more than "
                      f"0.05 on {moved} faces; argument step {step:.4f} (bound {bound:.4f}); "
                      f"viol_joint={d['viol_joint']:.1e}")
    # 16c. resolved waves with the dead zone: S2MAX in the dead zone, where the gate of round 4 is not; not S2MAX at
    # 40 cells per wavelength
    for mk, name, tagk in ((m7lo, f"gate8lo={GATE8LO}", "lo"), (m7wl, f"gate8win=4 gate8lo={GATE8LO}", "wl")):
        res, good = [], True
        for N, k, x8w, inside in ((200, 2, 0.0015, True), (200, 3, 0.118, True), (200, 5, 0.266, False)):
            keys = host4 + [f"k={k}", "amp=0.3", "T=0.2", "cfl=0.5"] + CONVERGED + [f"grestart={N + 8}"]
            ref = run_pos("wave", N, ["dose=lw", "s2=0.75"] + keys, "v16_wave_s2max")
            B = ref["state"].reshape(3, -1)
            rr = []
            for mkk, tag in ((mk, f"v16_wave_dead_{tagk}"), (m5, "v16_wave_gate")):
                d = run_pos("wave", N, ["dose=net", w] + mkk + keys, tag)
                A = d["state"].reshape(3, -1)
                rr.append(float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)])))
                good &= d["steps"] == ref["steps"]
            good &= (rr[0] <= 1e-12 and rr[1] > 1e-6) if inside else (rr[0] > 1e-6)
            res.append(f"{N / k:.1f} cells per wavelength (x8 = {x8w:g}; N={N}, k={k}, {ref['steps']} steps): dead zone "
                       f"{rr[0]:.1e}, the gate of round 4 {rr[1]:.1e}")
        check(f"{name}: a random network is S2MAX on waves in the dead zone, the gate of round 4 is not", good,
              "max over rho, u, p of max |state - S2MAX| / max |S2MAX| (converged solves): " + "; ".join(res)
              + " (required: <= 1e-12 with the dead zone and > 1e-6 without at 100 and 66.7 cells per wavelength; "
              "> 1e-6 with the dead zone at 40)")
    # 16d. gate8win=0 and gate8lo=0 write the output file of the run without the keys
    res, good = [], True
    for test, N_ in (("sod", 100), ("contact", 200), ("smooth", 100)):
        outs = []
        for j, keys in enumerate((m5, m5 + ["gate8lo=0"], m5 + ["gate8win=0"], m5 + ["gate8win=0", "gate8lo=0"])):
            fnj = os.path.join(S.RUNS, f"v16_same{j}.bin")
            subprocess.run([S.BIN, test, str(N_), "ldo", "dose=net", w, *keys, *host4, f"out={fnj}"], check=True,
                           capture_output=True)
            outs.append(open(fnj, "rb").read())
        same = all(o == outs[0] for o in outs[1:])
        good &= same
        res.append(f"{test} N={N_}: {'the same file' if same else 'DIFFERENT'}")
    check("gate8win=0, gate8lo=0 and both write the same output file as no key (random 12-input network)", good,
          "; ".join(res))
    # 16e. refused configurations
    net8 = os.path.join(S.BUILD, "net_random8_v12.txt")
    netio.save(net8, netio.init_random(seed=1))
    msg = "gate8lo is the dead zone of the gate"
    msgw = "gate8win is the window of the gate"
    refused = (   # keys, the key whose removal makes the configuration valid, expected message (stderr), exit status
        (["dose=net", w] + m5 + ["gate8win=-1"] + S.FIX2, "gate8win=-1", "gate8win must be an integer >= 0", 2),
        (["dose=net", w] + m5 + ["gate8win=1.5"] + S.FIX2, "gate8win=1.5", "gate8win must be an integer >= 0", 2),
        (["dose=net", w] + m5 + ["gate8win=nan"] + S.FIX2, "gate8win=nan", "gate8win must be an integer >= 0", 2),
        (["dose=net", w] + m5 + ["gate8win=x"] + S.FIX2, "gate8win=x", "bad value gate8win=x", 2),
        (["dose=net", w, "map4=1", "gate8win=8"] + S.FIX2, "gate8win=8", msgw, 2),
        (["dose=net", f"weights={net8}", "map4=1", "gate8win=8"] + S.FIX2, "gate8win=8", msgw, 2),
        (["dose=lw", "s2=0.75", "gate8win=8"] + S.FIX2, "gate8win=8", msgw, 2),
        (["dose=net", w] + m5 + ["gate8lo=-0.1"] + S.FIX2, "gate8lo=-0.1", "gate8lo must be finite and >= 0", 2),
        (["dose=net", w] + m5 + ["gate8lo=nan"] + S.FIX2, "gate8lo=nan", "gate8lo must be finite and >= 0", 2),
        (["dose=net", w] + m5 + ["gate8lo=inf"] + S.FIX2, "gate8lo=inf", "gate8lo must be finite and >= 0", 2),
        (["dose=net", w] + m5 + ["gate8lo=x"] + S.FIX2, "gate8lo=x", "bad value gate8lo=x", 2),
        (["dose=net", w] + m5 + ["gate8lo=0.4"] + S.FIX2, "gate8lo=0.4", msg, 2),
        (["dose=net", w] + m5 + ["gate8lo=0.5"] + S.FIX2, "gate8lo=0.5", msg, 2),
        (["dose=net", w] + m7 + ["gate8lo=0.4"] + S.FIX2, "gate8lo=0.4", msg, 2),
        (["dose=net", w, "map4=1", "gate8lo=0.2"] + S.FIX2, "gate8lo=0.2", msg, 2),
        (["dose=net", f"weights={net8}", "map4=1", "gate8lo=0.2"] + S.FIX2, "gate8lo=0.2", msg, 2),
        (["dose=lw", "s2=0.75", "gate8lo=0.2"] + S.FIX2, "gate8lo=0.2", msg, 2))
    good, res = run_refused(refused, w, {f"weights={net8}": "8 inputs"}, tag="v16_ref")
    check("round 7 (gate8win, gate8lo): refused configurations exit with status 2 (the valid variant runs)", good,
          " ".join(res))
    # 16f. the loop of the gate on resolved waves, with a trained network (learned/ROUND7.md)
    res, good = [], os.path.exists(ROUND6_NET)
    if not good:
        res.append(f"{ROUND6_NET} is missing")
    else:
        wt = f"weights={ROUND6_NET}"
        ratios = {}
        for k in (2, 3):
            N = 200
            keys = host4 + ["var=rho", f"k={k}", "amp=0.3", "u0=1.0", "T=1.0", "cfl=0.1"]
            x = (np.arange(N) + 0.5) / N
            exact = 1.0 + 0.3 * np.cos(2.0 * np.pi * k * (x - 1.0))
            e = {}
            for name, opts in (("S2MAX", ["dose=lw", "s2=0.75"]), ("round 4", ["dose=net", wt] + m5),
                               (f"gate8win={GATE8WIN}", ["dose=net", wt] + m7)):
                d = run_pos("wave", N, opts + keys, "v16_loop")
                e[name] = float(np.mean(np.abs(d["rho"] - exact)))
            ratios[k] = (e["round 4"] / e["S2MAX"], e[f"gate8win={GATE8WIN}"] / e["S2MAX"])
            res.append(f"{N / k:.1f} cells per wavelength (N={N}, k={k}): L1(rho) / S2MAX's {ratios[k][0]:.3f} with "
                       f"the gate of round 4, {ratios[k][1]:.3f} with gate8win={GATE8WIN}")
        good = ratios[2][0] > 1.3 and ratios[2][1] <= 1.005 and ratios[3][1] <= 0.9
    check(f"gate8win={GATE8WIN}: the final round-6 network of seed 2 on resolved entropy waves at cfl 0.1 (T = 1)",
          good, "; ".join(res) + " (required: > 1.3 and <= 1.005 at 100 cells per wavelength, <= 0.9 with the window "
          "at 66.7)")


OPTWIN = 8          # the window of the resolution of the one-step control, in faces (train.py; SPEC section 20)
OPT_AMAX = 1e4      # ldo1d::kOptAmax
ROUND7_NET = os.path.join(S.ROOT, "learned", "weights", "round7", "r7d_it250.txt")   # the final network of seed 0


def spec_res_parts(rho, periodic):
    """The two parts of R4 = (1/4) sqrt(num / den) of SPEC section 2 at every face (numpy; the cells of spec_x8)."""
    N = len(rho)
    rc = np.maximum(rho, RHO_MIN)
    f = np.arange(N + 1)

    def at(k):   # cell f + k
        i = f + k
        return rc[i % N] if periodic else rc[np.clip(i, 0, N - 1)]
    vm, v0, v1, v2, v3, v4 = (at(k) for k in (-3, -2, -1, 0, 1, 2))
    DL, DC, DR = v1 - v0, v2 - v1, v3 - v2
    T = (DR + DL) - 2.0 * DC
    Sd = 0.5 * (DR - DL)
    e0, e1, e2, e3 = (vm + v1) - 2.0 * v0, (v0 + v2) - 2.0 * v1, (v1 + v3) - 2.0 * v2, (v2 + v4) - 2.0 * v3
    Q = 0.5 * ((e3 + e0) - (e2 + e1))
    t = 1e-6 * (0.5 * (v1 + v2))
    return T * T + Q * Q, DC * DC + Sd * Sd + t * t


def spec_rw(rho, periodic, W):
    """SPEC section 20, face by face: Rw = (1/4) sqrt(sum num / sum den) over the faces within W faces of each face
    f = 0..N (periodic: face indices modulo N; otherwise the faces of the domain), with exact sums."""
    num, den = spec_res_parts(rho, periodic)
    N = len(rho)
    out = np.empty(N + 1)
    for f in range(N + 1):
        idx = ([(f + k) % N for k in range(-W, W + 1)] if periodic
               else [f + k for k in range(-W, W + 1) if 0 <= f + k <= N])
        out[f] = 0.25 * math.sqrt(math.fsum(num[idx]) / math.fsum(den[idx]))
    return out


def spec_v1(nu, R):
    """The one-step control of SPEC section 20 (numpy): 3/4 + w, w the real root of w^3 + A w - A / 4 = 0,
    A = 9 R (3 + nu^2)^2 / (128 nu^2) capped at OPT_AMAX (Cardano's c and d = A / (3 c), w = c - d)."""
    nu, R = np.asarray(nu, dtype=np.float64), np.asarray(R, dtype=np.float64)
    n2 = nu * nu
    A = np.minimum(OPT_AMAX, 9.0 * R * (3.0 + n2) ** 2 / np.maximum(128.0 * n2, 1e-300))
    c = np.cbrt(A / 8.0 + np.sqrt(A * A / 64.0 + A ** 3 / 27.0))
    cs = np.where(c > 0.0, c, 1.0)
    d = A / (3.0 * cs)      # w = c - d = (A / 4) / (c^2 + A / 3 + d^2): no cancellation
    return np.where(c > 0.0, 0.75 + 0.25 * A / (cs * cs + A / 3.0 + d * d), 0.75)


def spec_mapping8(x, layers, gate8, xg, v1):
    """(a, s2) of SPEC section 20 with gateopt (numpy forward pass): the gate of section 15 on the argument xg, the
    one-step control v1 under the closed gate, s2 = sc + n g8 z1 + n (1 - g8)(v1 - 3/4) for z1 >= 0, the clamp of
    section 12 and the gated level; also the gate factor."""
    z = netio.forward(x, layers)
    g8 = np.minimum(1.0, xg / gate8)
    z1 = g8 * z[:, 1]
    n = 1.0 - x[:, 0] * x[:, 0]
    sc = 0.75 * n
    s2 = np.where(z1 >= 0.0, sc + n * z1, sc + (sc + 3.0) * z1) + n * ((1.0 - g8) * (v1 - 0.75))
    return g8 * (np.clip(z[:, 0], -1.0, 1.0) + 1.0) - 1.0, np.minimum(S2_CAP * n, np.maximum(-3.0, s2)), g8


def mu_min_psi(nu, s2):
    """The lower edge of the exact band at (nu, s2) for s2 above the corner (0.75 (1 - nu^2) <= s2 <= 1.45 (1 -
    nu^2)), by bisection on Psi (psi_grid with 20001 points of S) between nu^2 and nu."""
    lo, hi = nu * nu, nu
    if psi_grid(lo, nu, s2, n=20001) <= 0.0:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if psi_grid(mid, nu, s2, n=20001) <= 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def one_step_error(nu, phi, v):
    """|G(phi) - exp(-i nu phi)| of the scalar scheme on the frontier at s2 = v (1 - nu^2)
    (G = 1 - 2 mu S - i nu sin(phi) (1 + (2/3) s2 S), S = sin^2(phi / 2), mu = mu_min(nu, s2))."""
    s2 = v * (1.0 - nu * nu)
    Sm = math.sin(0.5 * phi) ** 2
    mu = mu_min_psi(nu, s2)
    return abs(1.0 - 2.0 * mu * Sm - 1j * nu * math.sin(phi) * (1.0 + (2.0 / 3.0) * s2 * Sm) - np.exp(-1j * nu * phi))


def wave_l1(N, k, cfl, opts, tag, T=1.0):
    """L1 density error of the entropy wave rho = 1 + 0.3 cos(2 pi k x), u = 1 after the time T (N cells)."""
    d = run_pos("wave", N, opts + ["var=rho", f"k={k}", "amp=0.3", "u0=1.0", f"T={T!r}", f"cfl={cfl!r}"], tag)
    x = (np.arange(N) + 0.5) / N
    return float(np.mean(np.abs(d["rho"] - (1.0 + 0.3 * np.cos(2.0 * np.pi * k * (x - T))))))


def check_round8(check):
    """Check 17 (learned/SPEC.md, section 20) on the round-4 host S.FIX2 + fctrelax=0.25: the dose from the first
    step (sdose=1), the one-step control alone (dose=lw s2opt=1: S2OPT) and under the gate of the network
    (gateopt=1), with the window optwin=8."""
    host4 = S.FIX2 + RELAX
    m5 = ["map4=1", f"gate8={GATE8}", "floornu=1", f"floorw={FLOORW_DU}", "floordu=1"]
    m7 = m5[:2] + [f"gate8win={GATE8WIN}"] + m5[2:]
    m8 = m7 + ["gateopt=1", f"optwin={OPTWIN}"]
    s2opt = ["dose=lw", "s2opt=1", f"optwin={OPTWIN}"]
    nets12 = [os.path.join(S.BUILD, f"net_random12_{seed}.txt") for seed in (1, 2)]
    for seed, fn in zip((1, 2), nets12):   # (the networks of check 15)
        netio.save(fn, netio.init_random(sizes=netio.SIZES12, seed=seed))
    w = f"weights={nets12[0]}"
    # 17a. joint set, band, relaxed FCT bounds, validated domain, conservation
    round4_bounds(check, nets12, m8 + ["sdose=1"], "v17", n_in=12, rnd=8)
    cases = list(CASES9) + [("smooth", 200, []), ("colliding", 1000, []), ("blast", 200, [])]
    rows, fails = [], []
    for test, N, extra in cases:
        d = run_relax(test, N, s2opt + ["sdose=1"] + host4 + extra, "v17_s2opt")
        h = d["h"]
        good = (h[16] < 1e-12 and max(h[12], h[13]) < 1e-14 and h[19] < 1e-14 and d["outside"] == 0
                and bool(np.all(np.isfinite(d["state"]))) and d["relax"] is not None)
        if test in ("smooth", "colliding", "blast"):   # mass, momentum, energy at t = 0 and t = T
            good &= bool((np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)).max() < 1e-12)
        if not good:
            fails.append(" ".join([test, str(N)] + extra))
        rows.append((h[16], h[19], max(h[12], h[13]), h[18]))
    check(f"round 8 ({' '.join(s2opt)} sdose=1, FIX2 fctrelax=0.25): bounds, joint set, domain, conservation",
          not fails, f"{len(rows)} cases: max FCT violation {max(r[0] for r in rows):.1e}, viol_joint "
          f"{max(r[1] for r in rows):.1e}, band {max(r[2] for r in rows):.1e}, mean s2_eff "
          f"{min(r[3] for r in rows):.3f} .. {max(r[3] for r in rows):.3f}" + (f"; FAILED: {fails}" if fails else ""))
    # 17b. the one-step control against the exact amplification factor (numpy)
    kap, res = 0.0, []
    for nu in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97):
        model = 16.0 * nu * nu * (1.0 - nu * nu) / (9.0 * (3.0 + nu * nu))
        meas = (mu_min_psi(nu, 0.76 * (1.0 - nu * nu)) - nu * nu) / 1e-4
        kap = max(kap, abs(meas / model - 1.0))
        res.append(f"{nu:g}: {meas:.5f} ({model:.5f})")
    check("one-step control: mu_min - nu^2 = kappa w^2 near the corner, kappa = 16 nu^2 (1 - nu^2) / (9 (3 + nu^2))",
          kap < 0.03, "(mu_min(nu, 0.76 (1 - nu^2)) - nu^2) / 0.01^2 (model): " + ", ".join(res)
          + f"; largest relative difference {kap:.3f} (required: < 0.03)")
    rng = np.random.default_rng(8)
    nus, Rs = rng.uniform(1e-3, 1.0, 2000), 10.0 ** rng.uniform(-12.0, 0.0, 2000)
    wv = spec_v1(nus, Rs) - 0.75
    Av = np.minimum(OPT_AMAX, 9.0 * Rs * (3.0 + nus * nus) ** 2 / (128.0 * nus * nus))
    root = float(np.max(np.abs(wv ** 3 + Av * wv - 0.25 * Av) / (3.0 * wv * wv + Av)))   # the Newton correction
    lim = (float(spec_v1(0.5, 0.0)), float(spec_v1(0.0, 0.0)), float(spec_v1(0.0, 1e-6)), float(spec_v1(1e-9, 1.0)))
    check("one-step control: the real root of w^3 + A w - A / 4, in [0, 1/4); 3/4 exactly on a flat profile",
          root < 1e-15 and bool(np.all((wv >= 0.0) & (wv < 0.25))) and lim[0] == 0.75 and lim[1] == 0.75
          and abs(lim[2] - 1.0) < 2e-6 and abs(lim[3] - 1.0) < 2e-6,
          f"2000 random (nu, R): distance to the root, max |F(w)| / F'(w) with F = w^3 + A w - A/4 and w = v1 - 3/4: "
          f"{root:.1e} (required: < 1e-15), w in [{wv.min():.2e}, {wv.max():.6f}]; "
          f"v1(0.5, 0) = {lim[0]!r}, v1(0, 0) = {lim[1]!r}, v1(0, 1e-6) = {lim[2]:.7f}, v1(1e-9, 1) = {lim[3]:.7f}")
    worst, res, ratio = {}, [], {}
    vs = np.linspace(0.75, 1.45, 141)
    for nu in (0.1, 0.3, 0.5, 0.7, 0.9):
        row = []
        for cpw in (200.0, 100.0, 50.0, 100.0 / 3.0):
            phi = 2.0 * math.pi / cpw
            e = np.array([one_step_error(nu, phi, v) for v in vs])
            e1 = one_step_error(nu, phi, float(spec_v1(nu, math.sin(0.5 * phi) ** 2)))
            worst[cpw] = max(worst.get(cpw, 0.0), e1 / e.min())
            ratio[(nu, cpw)] = e1 / e[0]
            row.append(f"{e1 / e[0]:.3f} ({e.min() / e[0]:.3f} at v = {vs[int(np.argmin(e))]:.3f})")
        res.append(f"nu {nu:g}: " + ", ".join(row))
    w50, w33 = max(worst[c] for c in (200.0, 100.0, 50.0)), worst[100.0 / 3.0]
    check("one-step control: the one-step error on the frontier within 5 % of the smallest from 50 cells per "
          "wavelength up, within 10 % at 33.3 (nu 0.1 to 0.9)", w50 < 1.05 and w33 < 1.10,
          "error relative to the corner's at 200, 100, 50, 33.3 cells per wavelength (the smallest over v = "
          "0.75..1.45 in steps of 0.005): " + "; ".join(res) + f"; largest ratio to the smallest {w50:.3f} from 50 "
          f"cells up, {w33:.3f} at 33.3")
    # 17c. single modes, one step: the dumped s2 of S2OPT is the control at (x0, sin^2(pi k / N))
    N, worst, res, good = 200, {0: 0.0, OPTWIN: 0.0}, [], True
    for cfl in (0.1, 0.5, 0.9):
        for k in (1, 2, 4, 8, 20):
            vals = []
            for W in (0, OPTWIN):
                dfn = os.path.join(S.RUNS, "v17_mode.dump")
                subprocess.run([S.BIN, "wave", str(N), "ldo", "dose=lw", "s2opt=1", f"optwin={W}", *host4, "startup=0",
                                "var=rho", f"k={k}", "amp=0.3", "u0=1.0", f"cfl={cfl!r}", f"T={cfl / N!r}",
                                f"dump={dfn}", f"out={os.path.join(S.RUNS, 'v17_mode.bin')}"], check=True,
                               capture_output=True)
                D = np.fromfile(dfn).reshape(-1, NREC)
                v = D[:, 10] / (1.0 - D[:, 1] * D[:, 1])
                ref = spec_v1(D[:, 1], math.sin(math.pi * k / N) ** 2)
                worst[W] = max(worst[W], float(np.max(np.abs(v - ref))))
                good &= bool(np.all(np.abs(D[:, 1] - cfl) < 1e-12) and np.all(D[:, 9] == -1.0))
                vals.append(float(np.mean(v)))
            res.append(f"cfl {cfl:g}, {N / k:g} cells: {vals[0]:.4f}")
    check("S2OPT on single modes (one step): s2 / (1 - x0^2) = v1(x0, sin^2(pi k / N)) at every face, any window",
          good and worst[0] < 1e-6 and worst[OPTWIN] < 1e-7, "; ".join(res) + "; max |difference| over the faces: "
          f"{worst[0]:.1e} with optwin=0, {worst[OPTWIN]:.1e} with optwin={OPTWIN} (required: < 1e-6 and < 1e-7; the "
          "difference is the regularisation t of R4, largest at the crests of the longest wave, where D_C = 0)")
    # 17d. the dump of full runs against numpy, with Rw from the state before the last step (trace=)
    periodic_tests = {"smooth"}
    for label, opts, W, fn in ((f"S2OPT optwin=0", ["dose=lw", "s2opt=1"], 0, None),
                               (f"S2OPT optwin={OPTWIN}", s2opt, OPTWIN, None),
                               (f"gateopt=1 optwin={OPTWIN}", m8, OPTWIN, nets12[0]),
                               (f"gateopt=1 optwin={OPTWIN}", m8, OPTWIN, nets12[1]),
                               ("gateopt=1 optwin=0", m7 + ["gateopt=1"], 0, nets12[0])):
        layers = netio.load(fn) if fn else None
        for test, N in (("smooth", 200), ("contact", 200), ("sod", 400), ("lax", 200)):
            dfn, tfn = os.path.join(S.RUNS, "v17_net.dump"), os.path.join(S.RUNS, "v17_net.trace")
            d = S.run(test, N, "ldo", (["dose=net", f"weights={fn}"] if fn else []) + opts + ["sdose=1"] + host4
                      + [f"dump={dfn}", f"trace={tfn}"], "v17_net")
            D = np.fromfile(dfn).reshape(-1, NREC + (4 if fn else 0))
            R = np.fromfile(tfn).reshape(-1, 3 + 4 * N)
            os.remove(tfn)
            per = test in periodic_tests
            Rw = spec_rw(R[-2, 3:3 + N], per, W)       # the state before the last step
            v1 = spec_v1(D[:, 1], Rw)
            n = 1.0 - D[:, 1] * D[:, 1]
            if fn is None:
                es = float(np.max(np.abs(D[:, 10] - np.minimum(S2_CAP * n, v1 * n))))
                good = es < 1e-12 and bool(np.all(D[:, 9] == -1.0))
                detail = f"max|ds2|={es:.1e}; level -1 at every face"
            else:
                xg = window_mean(D[:, NREC], GATE8WIN, per)
                a, s2, g8 = spec_mapping8(np.concatenate([D[:, 1:9], D[:, NREC:NREC + 4]], axis=1), layers, GATE8, xg, v1)
                ea, es = float(np.max(np.abs(D[:, 9] - a))), float(np.max(np.abs(D[:, 10] - s2)))
                closed = xg == 0.0
                e0 = float(np.max(np.abs(D[closed, 10] - v1[closed] * n[closed]))) if closed.any() else 0.0
                n_part = int(np.sum((g8 > 0.0) & (g8 < 1.0)))
                good = (ea < 1e-12 and es < 1e-12 and bool(np.all(D[closed, 9] == -1.0)) and e0 < 1e-12
                        and (int(closed.sum()) > 0 or test == "smooth") and n_part > 0)
                detail = (f"max|da|={ea:.1e} max|ds2|={es:.1e}; gate closed on {int(closed.sum())} of {len(xg)} faces "
                          f"(there a = -1 and |s2 - v1 n| <= {e0:.1e}), partly open on {n_part}, open on "
                          f"{int(np.sum(g8 == 1.0))}")
            check(f"dump = numpy with the one-step control ({label}, sdose=1): {test}"
                  + (f" {os.path.basename(fn)}" if fn else ""), good and d["steps"] == len(R) - 1,
                  detail + f"; v1 in [{v1.min():.3f}, {v1.max():.3f}], Rw in [{Rw.min():.1e}, {Rw.max():.3f}]; "
                  f"viol_joint={d['viol_joint']:.1e}")
    # 17e. limits of the gate: closed (200 cells per wavelength) the network is S2OPT; open (10 cells) gateopt
    # changes nothing
    N = 200
    keys = host4 + ["k=1", "amp=0.3", "T=0.2", "cfl=0.5"] + CONVERGED + [f"grestart={N + 8}"]
    ref = run_pos("wave", N, s2opt + keys, "v17_closed_s2opt")
    cor = run_pos("wave", N, ["dose=lw", "s2=0.75"] + keys, "v17_closed_s2max")
    d = run_pos("wave", N, ["dose=net", w] + m8 + keys, "v17_closed_net")
    B = ref["state"].reshape(3, -1)

    def rel_state(x):
        A = x["state"].reshape(3, -1)
        return float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)]))
    r_net, r_cor = rel_state(d), rel_state(cor)
    check("gateopt=1: a random network is S2OPT on a wave of 200 cells per wavelength (the gate closed)",
          r_net <= 1e-12 and r_cor > 1e-6 and d["steps"] == ref["steps"],
          f"max over rho, u, p of max |state - S2OPT| / max |S2OPT| (converged solves, {ref['steps']} steps): the "
          f"network {r_net:.1e}, S2MAX {r_cor:.1e} (required: <= 1e-12 and > 1e-6)")
    res, good = [], True
    for T_ in (0.02, 0.1):
        keys = host4 + ["k=20", "amp=0.3", f"T={T_}", "cfl=0.5"]
        a = run_pos("wave", N, ["dose=net", w] + m7 + keys, "v17_open_a")
        b = run_pos("wave", N, ["dose=net", w] + m8 + keys, "v17_open_b")
        good &= a["bytes"] == b["bytes"]
        res.append(f"T = {T_}: {'the same file' if a['bytes'] == b['bytes'] else 'DIFFERENT'} ({a['steps']} steps)")
    check("gateopt=1 writes the output file of the run without it on a wave of 10 cells per wavelength (the gate open)",
          good, "; ".join(res))
    # 17f. the dose from the first step; the keys at their defaults
    res, good = [], True
    for test, N_ in (("sod", 100), ("smooth", 100), ("contact", 200)):
        Ds = []
        for extra in ([], ["sdose=1"]):
            dfn = os.path.join(S.RUNS, "v17_first.dump")
            subprocess.run([S.BIN, test, str(N_), "ldo", "dose=lw", "s2=0.75", *extra, *host4, "T=1e-5",
                            f"dump={dfn}", f"out={os.path.join(S.RUNS, 'v17_first.bin')}"], check=True,
                           capture_output=True)
            Ds.append(np.fromfile(dfn).reshape(-1, NREC))
        D0, D1 = Ds
        host_dose = bool(np.all(D0[:, 9] == 0.0) and np.all(D0[:, 10] == 0.0))
        own_dose = bool(np.all(D1[:, 9] == -1.0) and np.all(D1[:, 10] == 0.75 * (1.0 - D1[:, 1] * D1[:, 1])))
        same_nu = bool(np.array_equal(D0[:, 1], D1[:, 1]))
        good &= host_dose and own_dose and same_nu
        res.append(f"{test}: host dose without {host_dose}, the corner with {own_dose}, the same x0 {same_nu} "
                   f"(largest x0 {D1[:, 1].max():.2e})")
    check("sdose=1: the dose of the first step is the operator's (S2MAX: the corner), at the same Courant numbers",
          good, "; ".join(res))
    res, good = [], True
    for name, base, extra in (("dose=host", ["dose=host"], ["sdose=1"]),
                              ("S2MAX startup=0", ["dose=lw", "s2=0.75", "startup=0"], ["sdose=1"]),
                              ("S2MAX", ["dose=lw", "s2=0.75"], ["sdose=0", "s2opt=0", "gateopt=0", "optwin=0"]),
                              ("net", ["dose=net", w] + m7, ["sdose=0", "s2opt=0", "gateopt=0", "optwin=0"])):
        for test, N_ in (("sod", 100), ("smooth", 100)):
            a = run_pos(test, N_, base + host4, "v17_same_a")
            b = run_pos(test, N_, base + extra + host4, "v17_same_b")
            good &= a["bytes"] == b["bytes"]
            res.append(f"{name} + {' '.join(extra)} on {test}: {'the same file' if a['bytes'] == b['bytes'] else 'DIFFERENT'}")
    check("sdose=1 changes nothing with dose=host or startup=0; the keys of round 8 at 0 write the file without them",
          good, "; ".join(res))
    # 17g. resolved waves at T = 1 with sdose=1: S2OPT against S2MAX, and S2MAX against its run with the host dose
    # in the startup steps
    res, good = [], True
    for cfl, k, cpw in ((0.5, 2, 100.0), (0.9, 4, 50.0), (0.1, 1, 200.0)):
        e0 = wave_l1(200, k, cfl, ["dose=lw", "s2=0.75", "sdose=1"] + host4, "v17_wave")
        e1 = wave_l1(200, k, cfl, s2opt + ["sdose=1"] + host4, "v17_wave")
        good &= abs(e1 / e0 - ratio[(cfl, cpw)]) < 0.03
        res.append(f"cfl {cfl:g}, {cpw:g} cells per wavelength: {e1 / e0:.3f} (one-step errors: {ratio[(cfl, cpw)]:.3f})")
    eh = wave_l1(200, 4, 0.9, ["dose=lw", "s2=0.75"] + host4, "v17_wave")
    es = wave_l1(200, 4, 0.9, ["dose=lw", "s2=0.75", "sdose=1"] + host4, "v17_wave")
    check("S2OPT on resolved waves (T = 1, sdose=1): L1 / S2MAX's is the ratio of the one-step errors within 0.03",
          good and es <= 0.4 * eh, "; ".join(res) + f"; S2MAX at cfl 0.9, 50 cells per wavelength: {es:.3e} with "
          f"sdose=1, {eh:.3e} with the host dose in the 5 startup steps (ratio {es / eh:.3f}; required: <= 0.4)")
    # 17h. refused configurations
    msg, msgw, msgg = "s2opt is the one-step control", "optwin is the window of s2opt and gateopt", "gateopt sets the value"
    refused = (   # keys, the key whose removal makes the configuration valid, expected message (stderr), exit status
        (["dose=net", w] + m7 + ["s2opt=1"] + S.FIX2, "s2opt=1", msg, 2),
        (["dose=ev", "s2opt=1"] + S.FIX2, "s2opt=1", msg, 2),
        (["dose=lw", "s2opt=1", "s2f=0.85"] + S.FIX2, "s2opt=1", "s2opt excludes s2f and s2", 2),
        (["dose=lw", "s2opt=1", "s2=0.75"] + S.FIX2, "s2opt=1", "s2opt excludes s2f and s2", 2),
        (["dose=lw", "s2opt=1", "picard=2"], "s2opt=1", "s2opt needs picard = 3", 2),
        (["dose=lw", "s2opt=1", "closure=mk", "picard=3"], "s2opt=1", "s2opt needs the DK closure", 2),
        (["dose=lw", "s2=0.75", "gateopt=1"] + S.FIX2, "gateopt=1", msgg, 2),
        (["dose=net", w, "map4=1", "gateopt=1"] + S.FIX2, "gateopt=1", msgg, 2),
        (["dose=lw", "s2=0.75", f"optwin={OPTWIN}"] + S.FIX2, f"optwin={OPTWIN}", msgw, 2),
        (["dose=net", w] + m7 + [f"optwin={OPTWIN}"] + S.FIX2, f"optwin={OPTWIN}", msgw, 2),
        (["dose=lw", "s2opt=1", "optwin=-1"] + S.FIX2, "optwin=-1", "optwin must be an integer >= 0", 2),
        (["dose=lw", "s2opt=1", "optwin=1.5"] + S.FIX2, "optwin=1.5", "optwin must be an integer >= 0", 2),
        (["dose=lw", "s2opt=1", "optwin=nan"] + S.FIX2, "optwin=nan", "optwin must be an integer >= 0", 2),
        (["dose=lw", "s2opt=1", "optwin=x"] + S.FIX2, "optwin=x", "bad value optwin=x", 2),
        (["dose=net", w] + m8 + ["optwin=x"] + S.FIX2, "optwin=x", "bad value optwin=x", 2))
    good, res = run_refused(refused, w, tag="v17_ref")
    check("round 8 (s2opt, gateopt, optwin): refused configurations exit with status 2 (the valid variant runs)", good,
          " ".join(res))
    # 17i. a trained network: the value under the closed gate
    res, good = [], os.path.exists(ROUND7_NET)
    if not good:
        res.append(f"{ROUND7_NET} is missing")
    else:
        wt = f"weights={ROUND7_NET}"
        for k, top in ((1, 0.86), (2, 0.77)):
            e0 = wave_l1(200, k, 0.5, ["dose=lw", "s2=0.75", "sdose=1"] + host4, "v17_trained")
            e7 = wave_l1(200, k, 0.5, ["dose=net", wt] + m7 + ["sdose=1"] + host4, "v17_trained")
            e8 = wave_l1(200, k, 0.5, ["dose=net", wt] + m8 + ["sdose=1"] + host4, "v17_trained")
            good &= e7 / e0 >= 0.98 and e8 / e0 <= top
            res.append(f"{200 / k:g} cells per wavelength: L1(rho) / S2MAX's {e7 / e0:.3f} with the round-7 keys, "
                       f"{e8 / e0:.3f} with gateopt=1 optwin={OPTWIN} (required: >= 0.98 and <= {top})")
    check(f"gateopt=1 optwin={OPTWIN}: the final round-7 network of seed 0 on resolved entropy waves at cfl 0.5 "
          f"(T = 1, sdose=1)", good, "; ".join(res))


def main():
    S.build()
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name:60s} {detail}")

    # 1. bit-exact host reproduction (and no change from s2=0 and dump=)
    for test, N in (("sod", 200), ("smooth", 100), ("colliding", 1000), ("blast", 200), ("rpcontact", 200)):
        a = os.path.join(S.RUNS, "v_host.bin")
        b = os.path.join(S.RUNS, "v_ldo.bin")
        subprocess.run([S.BIN, test, str(N), "host", f"out={a}"], check=True, capture_output=True)
        subprocess.run([S.BIN, test, str(N), "ldo", "dose=host", f"out={b}"], check=True, capture_output=True)
        A, B = np.fromfile(a)[20:], np.fromfile(b)[20:]
        check(f"bit-identical host: {test} N={N}", np.array_equal(A, B), f"max|diff|={np.max(np.abs(A - B)):.1e}")
        if test != "rpcontact":   # (14 s per run without the host fix)
            c = os.path.join(S.RUNS, "v_ldo_s2.bin")
            subprocess.run([S.BIN, test, str(N), "ldo", "dose=host", "s2=0", f"dump={os.path.join(S.RUNS, 'v.dump')}",
                            f"out={c}"], check=True, capture_output=True)
            C = np.fromfile(c)
            check(f"bit-identical host with s2=0 dump=: {test} N={N}", C[20:].tobytes() == A.tobytes(),
                  f"max|diff|={np.max(np.abs(C[20:] - A)):.1e}")

    # 2-3. band and FCT bounds, 4. conservation (periodic tests); 6a. stored suite values; 6b. dispersion and network
    nets = []
    for seed in (1, 2):
        fn = os.path.join(S.BUILD, f"net_random{seed}.txt")
        netio.save(fn, netio.init_random(seed=seed))
        nets.append(fn)
    doses = (["dose=host"], ["dose=lw"], ["dose=lxf"], ["dose=ev", "cev=1"], ["dose=const", "a=-0.5"], ["dose=const", "a=0.5"])
    doses_s2 = (["dose=lw", "s2=0.5"], ["dose=lw", "s2=-1.5"], ["dose=const", "a=0.3", "s2=0.5"],
                ["dose=const", "a=0.3", "s2=-1.5"]) + tuple(["dose=net", f"weights={fn}"] for fn in nets)
    stored = json.load(open(os.path.join(S.RESULTS, "suite_1d.json")))
    refs = {c["test"]: c for c in S.cases(quick=True) if c["name"] in ("Sod", "Toro3", "RP0")}
    suite_label = {tuple(opts): label for label, (meth, opts) in S.METHODS.items() if label in ("LW-FCT", "EV-FCT", "host+fix")}
    for test, N, periodic in (("sod", 400, False), ("toro3", 400, False), ("rpcontact", 400, False),
                              ("smooth", 200, True), ("colliding", 2000, True), ("blast", 400, True)):
        for dose in doses + doses_s2:
            d = S.run(test, N, "ldo", dose + FIX, "v")
            tag = f"{test} {' '.join(o if not o.startswith('weights=') else os.path.basename(o) for o in dose)}"
            check(f"band [nu^2,1]: {tag}", max(d["viol_lo"], d["viol_hi"]) < 1e-14,
                  f"viol={max(d['viol_lo'], d['viol_hi']):.1e}")
            check(f"joint (mu,s2) set: {tag}", d["viol_joint"] < 1e-14,
                  f"viol_joint={d['viol_joint']:.1e} mean_s2={d['mean_s2']:+.3f} mean_a={d['mean_a']:+.3f}")
            check(f"FCT bounds: {tag}", d["fct_viol"] < 1e-12, f"viol={d['fct_viol']:.1e}")
            if periodic:
                rel = np.abs(d["tot1"] - d["tot0"]) / np.maximum(np.abs(d["tot0"]), 1.0)
                check(f"conservation (mass, momentum, energy): {tag}", rel.max() < 1e-12,
                      f"rel drift={rel[0]:.1e} {rel[1]:.1e} {rel[2]:.1e}")
            label = suite_label.get(tuple(dose + FIX))
            if label and test in refs and N == refs[test]["N"]:
                c = refs[test]
                L1 = float(np.mean(np.abs(d["rho"] - c["ref"])))
                want = stored[c["name"]][label]["L1"]
                check(f"stored suite value reproduced: {c['name']} {label}", L1 == want, f"L1={L1!r} stored={want!r}")

    # 5. Picard-2 cap: uniform M = 1 flow with 1e-6 noise, nu = 0.9, Lax-Friedrichs dose, about 4270 steps
    def noise(opts):
        d = S.run("noise", 64, "ldo", ["dose=lxf"] + opts, "v_noise")
        return float(np.max(np.abs(d["rho"] - d["rho"].mean()))), max(d["viol_lo"], d["viol_hi"])
    amp, viol = noise([])
    check("Picard-2 cap: LxF dose, picard 2, capped: noise decays", amp < 1e-6 and viol < 1e-14,
          f"max|rho-mean|={amp:.1e} (initial ~1e-6), band viol={viol:.1e}")
    amp, _ = noise(["p2cap=0"])
    check("Picard-2 cap: LxF dose, picard 2, uncapped: noise grows", amp > 1e-5, f"max|rho-mean|={amp:.1e}")
    amp, _ = noise(["p2cap=0", "picard=3"])
    check("Picard-2 cap: LxF dose, picard 3, uncapped: noise decays", amp < 1e-6, f"max|rho-mean|={amp:.1e}")

    # 6c. dump: features of an initial state (one step of length T1, shorter than the acoustic time step)
    T1 = 1e-7
    for test, N, periodic in (("colliding", 400, True), ("blast", 100, True), ("toromod", 200, False), ("rpcontact", 100, False)):
        d0 = S.run(test, N, "ldo", ["dose=host", "T=0"], "v_f0")      # the initial state (rho, u, p), no step
        h = np.fromfile(os.path.join(S.RUNS, f"{test}_N{N}_v_f0.bin"))[:20]
        n, eps, dx = int(h[0]), h[3], (h[2] - h[1]) / int(h[0])
        r0, u0, p0 = d0["rho"], d0["u"], d0["p"]
        q0 = r0 * u0
        x, nu = spec_features(r0, q0, p0 / (G - 1.0) + 0.5 * eps * r0 * u0 * u0, eps, T1 / dx, periodic)
        D = run_dump(test, N, ["dose=host", f"T={T1}"], "v_f1")["dump"]
        err = np.max(np.abs(D[:, 1:9] - x), axis=0)
        check(f"dump features = numpy SPEC section 2: {test} N={N}",
              D.shape == (n + 1, NREC) and np.array_equal(D[:, 0], np.arange(n + 1)) and err.max() < 1e-12
              and np.max(np.abs(D[:, 14] - nu) / nu) < 1e-12,
              "max|dx_k|=" + " ".join(f"{e:.0e}" for e in err) + "; max|x_k| " + " ".join(f"{v:.1g}" for v in np.abs(x).max(0)))
    # 6c. dump: network output mapping on the last step of full runs
    for fn in nets:
        layers = netio.load(fn)
        for test, N, opts in (("smooth", 200, FIX), ("colliding", 1000, FIX), ("sod", 400, FIX), ("sod", 200, [])):
            d = run_dump(test, N, ["dose=net", f"weights={fn}"] + opts, "v_net")
            D = d["dump"]
            cap2 = "picard=3" not in opts
            a, s2 = spec_mapping(D[:, 1:9], layers, cap2)
            ea, es = np.max(np.abs(D[:, 9] - a)), np.max(np.abs(D[:, 10] - s2))
            al = D[:, 11]
            check(f"dump (a, s2) = netio.forward + mapping: {test} {os.path.basename(fn)}{'' if opts else ' picard=2'}",
                  ea < 1e-13 and es < 1e-13 and al.min() >= 0.0 and al.max() <= 1.0 and np.array_equal(D[:, 13], al * D[:, 10]),
                  f"max|da|={ea:.1e} max|ds2|={es:.1e} s2 in [{D[:, 10].min():+.2f}, {D[:, 10].max():+.2f}] "
                  f"min alpha={al.min():.2f} viol_joint={d['viol_joint']:.1e}")
    # 6c. dump: constant s2 is clamped into [-3, 0.75 (1 - x0^2)], a is the dose level
    for s2c in (0.5, -1.5, 2.0, -5.0):
        for test, N, opts, lvl in (("smooth", 200, ["dose=lw"], -1.0), ("sod", 200, ["dose=const", "a=0.3"], 0.3)):
            d = run_dump(test, N, opts + [f"s2={s2c}"] + FIX, "v_s2")
            D = d["dump"]
            want = np.minimum(0.75 * (1.0 - D[:, 1] * D[:, 1]), max(-3.0, s2c))
            check(f"dump s2 = clamp(s2={s2c}), a = {lvl}: {test}", np.array_equal(D[:, 10], want) and np.all(D[:, 9] == lvl),
                  f"s2 in [{D[:, 10].min():+.3f}, {D[:, 10].max():+.3f}] mean_s2={d['mean_s2']:+.3f} viol_joint={d['viol_joint']:.1e}")
    # 6c. dump: the level is recorded clamped (dose=const a=-3 runs as a=-1, bit for bit)
    d3, d1 = run_dump("sod", 200, ["dose=const", "a=-3"] + FIX, "v_a3"), run_dump("sod", 200, ["dose=lw"] + FIX, "v_a1")
    check("dump/mean_a record the clamped level: sod dose=const a=-3 == dose=lw",
          np.all(d3["dump"][:, 9] == -1.0) and d3["mean_a"] == d1["mean_a"] and np.array_equal(d3["rho"], d1["rho"]),
          f"dump a in [{d3['dump'][:, 9].min():+.1f}, {d3['dump'][:, 9].max():+.1f}], mean_a {d3['mean_a']:+.4f} / {d1['mean_a']:+.4f}")
    # 6d. mirror symmetry of the features (SPEC section 2) at stagnation: a stationary wave (u = 0 everywhere, so every
    # face is a stagnation point; rho = 1 + 0.5 cos(2 pi 12 x), periodic, N = 64), mirror x -> 1 - x: face f and face
    # N - f. The rule before round 1's fix (u_f >= 0 takes the c_0 side) gives |phi_L - phi_R| there.
    d = run_dump("wave", 64, ["dose=host", "T=1e-7", "u0=0", "k=12", "amp=0.5"], "v_mir")
    D = d["dump"]
    mirror = D[(len(D) - 1) - np.arange(len(D)), 1:9]
    mir = float(np.max(np.abs(D[:, 1:9] - mirror)))
    r_ = np.maximum(d["rho"], RHO_MIN)
    f_ = np.arange(65)
    v0, v1, v2, v3 = (r_[(f_ - 2 + kk) % 64] for kk in range(4))
    ph = lambda a_, b_, ref: 2 * a_ * b_ / (a_ ** 2 + b_ ** 2 + (1e-6 * ref) ** 2)
    old_rule = float(np.max(np.abs(ph(v1 - v0, v2 - v1, 0.5 * (v1 + v2)) - ph(v3 - v2, v2 - v1, 0.5 * (v1 + v2)))))
    check("features mirror symmetric at stagnation: stationary wave N=64, face f vs N-f", mir < 1e-12 and old_rule > 0.5,
          f"max |x(f) - x(N-f)| = {mir:.1e} (the u_f >= 0 rule: {old_rule:.2f}); x4 range [{D[:, 5].min():+.2f}, {D[:, 5].max():+.2f}]")

    # 7. coupled-step stability (SPEC section 4.1)
    phis = np.linspace(1e-3, np.pi, 721)
    N32, k15 = 32, 15
    worst_in, worst_cpp, worst_mat = -1.0, -1.0, 0.0
    for (pic, ce, cap), D in DOMAINS.items():
        for M in (0.01, 0.5, 1.0, 1.5, 1.75, 2.0, 3.0, 5.35, 10.0):
            for frac in (1.0, 0.6):
                nu = min(frac * nu_limit(D, M), 0.9999)   # (a velocity wave needs nu (1 + amp) < 1 for one step)
                for a in (-1.0, 0.0, 1.0):
                    for s2 in (-3.0, 0.0, 3.0):        # clamped to the s2 range: s2_lo, 0, s2_hi
                        mu, s2c = model_point(nu, a, s2, pic, cap)
                        r = np.abs(np.linalg.eigvals(coupled_matrix(phis, nu, M, mu, s2c, pic, ce))).max()
                        worst_in = max(worst_in, r - 1.0)
                        if frac == 1.0:
                            Gc = cpp_matrix(nu, M, a, s2, pic, ce, cap, N=N32, k=k15, tag="v_mode")
                            Gm = coupled_matrix([2 * np.pi * k15 / N32], nu, M, mu, s2c, pic, ce)[0]
                            err = float(np.abs(Gc - Gm).max() / max(1.0, np.abs(Gm).max()))
                            worst_mat = max(worst_mat, err / matrix_tol(M))
                            worst_cpp = max(worst_cpp, np.abs(np.linalg.eigvals(Gc)).max() - 1.0)
    check("stability: product-set corners inside the validated domains (model, 721 phi)", worst_in <= 1e-9,
          f"3 configurations x 9 Mach numbers in [0.01, 10] x nu in {{nu_limit, 0.6 nu_limit}} x 9 corners: "
          f"max(rho-1) = {worst_in:.1e}")
    check("stability: C++ one-step matrix = linear model at the corners on the guard curve", worst_mat <= 1.0,
          f"max |G_cpp - G_model| / max(1, |G|) / tol = {worst_mat:.2f} (tol 1e-6 for M >= 0.1, 5e-5 below: round-off "
          f"of the low-Mach pressure coupling; k = 15 of 32, 243 matrices)")
    check("stability: C++ spectral radius at the corners on the guard curve", worst_cpp <= 1e-9,
          f"max(rho-1) = {worst_cpp:.1e}")
    for (pic, ce, cap), nu, M, a, s2, label in (((3, 1, 1), 0.95, 2.0, 0.0, 0.0, "host fix, host dose"),
                                                ((3, 1, 1), 0.85, 5.35, 1.0, 3.0, "host fix, rptwoshocks far field"),
                                                ((3, 0, 1), 0.95, 5.0, 1.0, 3.0, "ce=0 picard=3"),
                                                ((2, 0, 1), 0.95, 1.2, 1.0, 0.0, "upstream picard=2 cap")):
        mu, s2c = model_point(nu, a, s2, pic, cap)
        rk = [np.abs(np.linalg.eigvals(coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2c, pic, ce)[0])).max()
              for k in range(1, N32 // 2 + 1)]
        kw = 1 + int(np.argmax(rk))
        Gc = cpp_matrix(nu, M, a, s2, pic, ce, cap, N=N32, k=kw, tag="v_mode")
        rc = np.abs(np.linalg.eigvals(Gc)).max()
        check(f"stability: outside the domain unstable ({label}: nu={nu}, M={M})", rc > 1.0 + 1e-4 and abs(rc - rk[kw - 1]) < 1e-6,
              f"nu_limit = {nu_limit(DOMAINS[(pic, ce, cap)], M):.3f}; spectral radius at k={kw}: C++ {rc:.6f}, model {rk[kw - 1]:.6f}")
    # Mach guard end to end: rptwoshocks (far field M = 5.35) with the host fix at cfl 0.9
    import exact_riemann
    S.ucfg.EPS = 1.0
    xr = (np.arange(200) + 0.5) / 200
    rex = exact_riemann.solve(xr, 0.8, 0.5, (1.0, 2.0, 0.1), (1.0, -2.0, 0.1))[0]
    for mg in ("1", "0"):
        args = [S.BIN, "rptwoshocks", "200", "ldo", "dose=host", *FIX, "cfl=0.9", f"mguard={mg}",
                f"out={os.path.join(S.RUNS, 'v_guard.bin')}"]
        r = subprocess.run(args, capture_output=True, text=True, check=True)
        raw = np.fromfile(os.path.join(S.RUNS, "v_guard.bin"))
        L1 = float(np.mean(np.abs(raw[20:220] - rex)))
        dom = [ln for ln in r.stdout.splitlines() if ln.startswith("stability domain")][0]
        outside = int(dom.split("faces outside ")[1].split(",")[0])
        if mg == "1":
            check("Mach guard: rptwoshocks N=200 host fix cfl 0.9 (guard on) stable", L1 < 0.1 and raw[15] == 0 and outside == 0,
                  f"L1(rho)={L1:.4f} (0.0638 at cfl 0.4) p-floor clips={int(raw[15])} faces outside={outside}")
        else:
            check("Mach guard: rptwoshocks N=200 host fix cfl 0.9 (guard off) unstable", L1 > 0.5 and outside > 0,
                  f"L1(rho)={L1:.4f} p-floor clips={int(raw[15])} faces outside={outside} viol_joint={raw[19]:.1e}")
    # refused configurations (SPEC section 4.1): exit status 2
    refused = (["ce=1", "picard=2"], ["ce=1", "picard=4"], ["picard=0"], ["closure=mk", "dose=lw", "s2=0.5"],
               ["closure=mk", "dose=net", f"weights={nets[0]}"], ["mguard=1", "picard=4"], ["mguard=1", "p2cap=0"],
               ["cfl=1.1"], ["cfl=0"])
    codes = [subprocess.run([S.BIN, "sod", "50", "ldo", *keys, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode for keys in refused]
    check("refused configurations exit with status 2", all(c == 2 for c in codes),
          " ".join(f"[{' '.join(k for k in keys if not k.startswith('weights='))}]:{c}" for keys, c in zip(refused, codes)))

    # 8. pressure positivity, round 2 (learned/SPEC.md, section 11)
    # 8a. pos=0 and pos=1 identical wherever the pos=1 run floors nothing
    doses8 = (("host fix", ["dose=host"]), ("LW-FCT", ["dose=lw"]), ("LW-FCT+s2=0.75", ["dose=lw", "s2=0.75"]),
              ("net", ["dose=net", f"weights={nets[0]}"]))
    floored = []
    for test, N, extra in [(c[0], 400, []) for c in S.RIEMANN.values()] + [("smooth", 100, ["cfl=0.4"])]:
        same, notes = True, []
        for label, dose in doses8:
            d0 = run_pos(test, N, dose + S.FIX + extra, "v_pos0")
            d1 = run_pos(test, N, dose + S.FIX2 + extra, "v_pos1")
            if (d1["pos"]["pos_floored_solve"] == 0 and d1["pos"]["pos_floored_final"] == 0
                    and d1["pos"]["pos_relax_cells"] == 0):
                ident = d0["bytes"] == d1["bytes"]
                same &= ident
                notes.append(f"{label} {'identical' if ident else 'DIFFERENT'}")
            else:
                floored.append((test, N, label, d0, d1))
                notes.append(f"{label} floors or relaxes")
        check(f"pos=0 vs FIX2 output files where nothing floors or relaxes: {test} N={N}", same, "; ".join(notes))
    okf = all(d1["h"][15] == 0 and d1["pos"]["pos_nonconv"] == 0 and np.all(np.isfinite(d1["state"]))
              for _, _, _, _, d1 in floored)
    check("pos=1 runs of 8a that floor: no p-floor clips, converged Newton solves, finite", okf,
          "; ".join(f"{t} N={n} {lab}: {pos_summary(d1)}, steps {d1['steps']} (pos=0: {d0['steps']}, "
                    f"{int(d0['h'][15])} clips)" for t, n, lab, d0, d1 in floored) or "no run floors")
    # 8b. positivity cases with the round-2 host
    doses8b = (("LW-FCT", ["dose=lw"]), ("S2MAX", ["dose=lw", "s2=0.75"]), ("net", ["dose=net", f"weights={nets[0]}"]))
    N = 400
    xr = (np.arange(N) + 0.5) / N
    S.ucfg.EPS = 1.0
    for label, test, keys, ex in POS_CASES:
        rex = exact_riemann.solve(xr, ex[3], ex[2], ex[0], ex[1])[0] if ex else None
        periodic = "bc=periodic" in keys
        for dl, dose in doses8b:
            d1 = run_pos(test, N, keys + dose + S.FIX2, "v_pos1")                                   # default gtol
            dc = run_pos(test, N, keys + dose + S.FIX2 + CONVERGED + [f"grestart={N + 8}"], "v_pos1c")   # converged
            dp = run_pos(test, N, keys + dose + S.FIX2_PAPER, "v_pos1p")                            # paper alone
            d0 = run_pos(test, N, keys + dose + S.FIX, "v_pos0")                                    # round 1
            fails, drift = [], {}
            for d, how in ((d1, "default gtol"), (dc, "gtol 1e-14"), (dp, "prelax=0")):
                h, ps = d["h"], d["pos"]
                if h[15] != 0:
                    fails.append(f"{how}: {int(h[15])} p-floor clips")
                if ps["pos_nonconv"] != 0:
                    fails.append(f"{how}: {int(ps['pos_nonconv'])} non-converged Newton solves")
                if not (np.all(np.isfinite(d["state"])) and np.all(np.isfinite(h))):
                    fails.append(f"{how}: non-finite state")
                if not h[19] < 1e-14:
                    fails.append(f"{how}: viol_joint {h[19]:.1e}")
                if not h[16] < 1e-12:
                    fails.append(f"{how}: FCT bound violation {h[16]:.1e}")
                if periodic:
                    drift[how] = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
                    if not drift[how].max() < 1e-13:
                        fails.append(f"{how}: conservation drift {drift[how].max():.1e}")
            # Theorem 1 / Corollary 1 hold up to the linear-solve error divided by M: checked on converged solves
            pc, pd = dc["pos"], d1["pos"]
            rmin, rmar = pc["pos_min_p"] / (THETA * P_EPS) - 1.0, pc["pos_margin"] / P_EPS
            if not rmin >= -1e-12:
                fails.append(f"gtol 1e-14: min p / (theta p_eps) - 1 = {rmin:.1e}")
            if not rmar >= -1e-12:
                fails.append(f"gtol 1e-14: Theorem 1 margin {rmar:.1e} p_eps")
            info = (f"clips 0, nonconv 0, viol_joint {max(d1['h'][19], dc['h'][19]):.1e}, fct "
                    f"{max(d1['h'][16], dc['h'][16]):.1e}; gtol 1e-14: min p/(theta p_eps) - 1 = {rmin:+.1e}, margin "
                    f"{rmar:+.1e} p_eps (default gtol: {pd['pos_min_p'] / (THETA * P_EPS) - 1.0:+.1e}, "
                    f"{pd['pos_margin'] / P_EPS:+.1e} p_eps)")
            if periodic:
                info += "; drift (mass, momentum, energy) " + " ".join(f"{v:.1e}" for v in drift["default gtol"])
            check(f"positivity (FIX2): {label}, {dl}", not fails, "; ".join(fails) if fails else info)
            L1 = [f"{np.mean(np.abs(d['rho'] - rex)):.4e}" if rex is not None else "-" for d in (d0, dp, d1)]
            print(f"      {label}, {dl}: FIX2 {pos_summary(d1)}, relaxed cells {int(d1['pos']['pos_relax_cells'])}, "
                  f"steps {d1['steps']} (pos=0 {d0['steps']}, {int(d0['h'][15])} p-floor clips); L1(rho) vs exact: "
                  f"pos=0 {L1[0]}, prelax=0 {L1[1]}, FIX2 {L1[2]}")
            if periodic:   # round 1 on the same case: its clips create energy
                h0 = d0["h"]
                dE0 = abs(h0[10] - h0[7]) / max(abs(h0[7]), 1.0)
                check(f"pos=0 (round 1) clips break energy conservation: {label}, {dl}", h0[15] == 0 or dE0 > 1e-13,
                      f"pos=0: {int(h0[15])} p-floor clips, energy drift {dE0:.1e}; pos=1: 0 clips, energy drift "
                      f"{drift['default gtol'][2]:.1e}")
    # 8c. refused positivity configurations: exit status 2
    refused8 = (["pos=1"], ["pos=1", "ce=0", "picard=3"], ["pos=1", *S.FIX, "closure=mk"], ["prelax=1", *S.FIX],
                ["pos=1", *S.FIX, "unknownkey=1"], ["pos=1", *S.FIX, "bc=periodic"], ["pos=1", *S.FIX, "x0=0.3"]) \
        + tuple(["pos=1", *S.FIX, k] for k in ("peps=0", "peps=-1e-7", "peps=nan", "peps=inf", "ptheta=0", "ptheta=1",
                                                "ptheta=1.5", "pm0=2.5", "pm0=1", "pm0=inf", "pnewton=0"))
    codes = [subprocess.run([S.BIN, "sod", "50", "ldo", *keys, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode for keys in refused8]
    ok_run = subprocess.run([S.BIN, "sod", "50", "ldo", *S.FIX2, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode
    check("positivity: refused configurations exit with status 2 (FIX2 itself runs)",
          all(c == 2 for c in codes) and ok_run == 0,
          " ".join(f"[{' '.join(k for k in keys if k not in S.FIX)}]:{c}" for keys, c in zip(refused8, codes))
          + f"; FIX2: {ok_run}")
    # 8d. the floor relaxation on the cases that fail without it
    near = ["rL=1", "rR=1", "pL=0.4", "pR=0.4", "uL=-3", "uR=3", "T=0.11", "cfl=0.1", "dose=lw", "s2=0.75"]
    trc = os.path.join(S.RUNS, "v_relax.trace")
    d2 = run_pos("rp", 200, near + S.FIX2 + [f"trace={trc}"], "v_relax")
    rec = np.fromfile(trc).reshape(-1, 3 + 4 * 200)          # steps t dt | rho q E p of every state of the run
    os.remove(trc)
    u2 = np.abs(rec[:, 3 + 200:3 + 400] / np.maximum(rec[:, 3:3 + 200], 1e-12))
    dpp = run_pos("rp", 200, near + S.FIX2_PAPER, "v_relaxp")
    good = (np.all(np.isfinite(d2["state"])) and np.all(np.isfinite(d2["h"])) and u2.max() <= 6.0
            and d2["pos"]["pos_relax_cells"] > 0 and d2["h"][15] == 0)
    check("floor relaxation: near-vacuum rp u=-+3 p=0.4, cfl 0.1, S2MAX, N=200 completes", good,
          f"max|u| over the run {u2.max():.3f} ({len(rec)} states), relaxed cells {int(d2['pos']['pos_relax_cells'])}, {pos_summary(d2)}; prelax=0: "
          f"{'finite' if np.all(np.isfinite(dpp['state'])) else 'non-finite'}, steps {dpp['steps']}")
    per = ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=5", "uR=-5", "T=0.2", "cfl=0.1", "dose=lw"]
    d2 = run_pos("rp", 200, per + S.FIX2, "v_relax")
    h = d2["h"]
    drift = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
    good = (np.all(np.isfinite(d2["state"])) and drift.max() < 1e-13 and d2["pos"]["pos_relax_cells"] > 0
            and h[15] == 0)
    check("floor relaxation: periodic rp u=+-5 p=0.1, cfl 0.1, LW-FCT, N=200 completes, conservative", good,
          f"drift (mass, momentum, energy) {' '.join(f'{v:.1e}' for v in drift)}, relaxed cells "
          f"{int(d2['pos']['pos_relax_cells'])}, converted energy {d2['pos']['pos_relax_energy']:.3e}")
    lb = ["rL=1", "uL=0", "pL=0.04", "rR=1e-3", "uR=0", "pR=4e-11", "x0=0.25", "T=0.9", "cfl=0.9", "dose=host"]
    xr = (np.arange(400) + 0.5) / 400
    rex = exact_riemann.solve(xr, 0.9, 0.25, (1.0, 0.0, 0.04), (1e-3, 0.0, 4e-11))[0]
    L1 = {}
    for how, opts in (("FIX2", S.FIX2), ("prelax=0", S.FIX2_PAPER), ("pos=0", S.FIX)):
        d = run_pos("rp", 400, lb + opts, "v_relax")
        L1[how] = float(np.mean(np.abs(d["rho"] - rex)))
        if how == "FIX2":
            nrel = d["pos"]["pos_relax_cells"]
    check("floor relaxation: LeBlanc tube, N=400, cfl 0.9, host dose: L1(rho) <= 6e-3", L1["FIX2"] <= 6e-3 and nrel > 0,
          f"L1(rho): FIX2 {L1['FIX2']:.3e} (relaxed cells {int(nrel)}), prelax=0 {L1['prelax=0']:.3e}, "
          f"pos=0 {L1['pos=0']:.3e}")

    # 9. output mapping on the exact joint set, round 2 (learned/SPEC.md, section 12)
    check_map2(check, nets)
    # 10. FCT bounds relaxed at smooth extrema, round 3 (learned/SPEC.md, section 13)
    check_relax(check, nets)
    # 11. round 4: the resolution feature x8 and the level mapping map3 (learned/SPEC.md, sections 2 and 14)
    check_round4(check)
    # 12. round 4: the level as a dissipation floor (map4) and the gate (learned/SPEC.md, section 15)
    check_round4b(check)
    # 13. round 4: the floor in units of a face Courant number (learned/SPEC.md, section 16)
    check_floornu(check)
    # 14. round 5: the monotonicity feature x9 (learned/SPEC.md, sections 2 and 17)
    check_round5(check)
    # 15. round 6: the front features x10, x11 (learned/SPEC.md, sections 2 and 18)
    check_round6(check)
    check_round7(check)
    # 17. round 8: the dose from the first step and the one-step control (learned/SPEC.md, section 20)
    check_round8(check)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
