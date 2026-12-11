"""Operator-level and statistical cross-checks of the two trajectory algorithms."""
import unittest

import numpy as np

from src.dynamics import SectorModel
from src.oracle import Lattice
from src.sampling import Bath, LocalChannel, parity
from scripts.run_sampling import probes


class SamplingTest(unittest.TestCase):
    def test_terminal_and_one_jump(self):
        for radius in (None, 0, 1):
            model = Bath(Lattice(2), .12, .23, radius)
            ref = SectorModel(model.lat, .12, .23, radius)
            for channel in ("rotation", "damping", "reset", "bitflip"):
                src = LocalChannel.on_edge(model, 0, channel)
                rho = ref.initial(0, channel)
                s = ref.labels
                for h in src.h:
                    z = src.terminal(model, s, h)
                    norm = np.sqrt(ref.q * ref.q[s ^ h])
                    np.testing.assert_allclose(z, rho[h]/norm, atol=3e-14)
                    for edge in (0, 1, 4):
                        u, w, signs = model.backward_rows(np.full(len(s), edge), s, h)
                        mapped = np.sum(np.exp(w) * signs * z[u], axis=1)
                        np.testing.assert_allclose(mapped, ref.edge_action(rho[h],edge,h)/norm, atol=2e-14)

    def test_coherent_merging(self):
        model = Bath(Lattice(2), .2, .1)
        s = np.arange(256)
        # The adjacent plaquette fixes |ell> and shares its shift with I.
        channel = LocalChannel([[(.5, (0, 0, 1)), (.5, (0, 1, 1))],
                                [(.5, (0, 0, 1)), (-.5, (0, 1, 1))]])
        ids, a = channel.draw(np.random.default_rng(4), s)
        np.testing.assert_array_equal(ids[:,0], s)
        np.testing.assert_allclose(abs(a),1)
        np.testing.assert_allclose(channel.terminal(model,s,0),1)

    def test_forward_jump_support_and_norm(self):
        model = Bath(Lattice(2), .12, .17, 1)
        gen = np.random.default_rng(8745)
        for ch in ("rotation", "reset", "damping"):
            src = LocalChannel.on_edge(model,1,ch)
            s, a = src.draw(gen, model.draw_target(gen,700))
            offsets = s ^ s[:,:1]
            for _ in range(3):
                s, a = model.forward_step(gen, gen.integers(8,size=len(s)), s, a)
                np.testing.assert_array_equal(s ^ s[:,:1],offsets)
                np.testing.assert_allclose(np.sum(abs(a)**2,axis=1),1)
            self.assertLessEqual(s.shape[1],4)

    def test_mc_against_reference(self):
        t = .25
        for radius in (None,1):
            model = Bath(Lattice(2),.2,.2,radius)
            ref = SectorModel(model.lat,.2,.2,radius)
            src = LocalChannel.on_edge(model,0,"rotation")
            rho = ref.evolve(ref.initial(0,"rotation"),t)
            obs = probes(model,0)
            samples = model.forward(np.random.default_rng(6543),src,32768,[t],obs)[0]
            for name, (h, mask, phase) in obs.items():
                expectation = np.sum(rho.get(h,0)*phase*parity(ref.labels & mask)).real
                estimate = samples[name]
                self.assertLessEqual(abs(expectation-estimate.mean()), 5*estimate.std()/np.sqrt(len(estimate))+1e-14)
            pop,coh,_ = model.replicate(np.random.SeedSequence(5413),src,32768,t)
            for draws,key in [(pop,"E2_pop"),(coh,"E2_coh"),(pop+coh,"E2")]:
                truth = ref.metrics(rho,0)[key]**2
                self.assertLessEqual(abs(draws.mean()-truth), 5*draws.std()/np.sqrt(len(draws))+1e-14)

    def test_regional_compression(self):
        from src.sampling_large import PathBath
        gen = np.random.default_rng(1841)
        for radius in (None, 1, 2):
            lat = Lattice(3)
            a = PathBath(lat, .16, .18, radius)
            b = Bath(lat, .16, .18, radius)
            s = b.draw_target(gen, 24).reshape(8,3)
            e = gen.integers(lat.N, size=(8,1))
            for u,v in zip(a.forward_keep(e,s), b.forward_keep(e,s)):
                np.testing.assert_allclose(u,v,atol=3e-15)
        # L=6 labels require 72 bits in the combined basis.
        m = PathBath(Lattice(6), .5, .5, 1)
        ch = LocalChannel.on_edge(m,1,"reset")
        samples = m.forward(gen,ch,512,[0,.5],{"edge_Z":m.basis.pauli(1,"Z")})
        np.testing.assert_allclose(samples[0]["edge_Z"],1.)
        self.assertLess(abs(samples[1]["edge_Z"].mean()-np.exp(-.5)),.15)

    def test_nested_and_many_replicas(self):
        from src.sampling import multi_replica, nested_trace
        m = Bath(Lattice(2),.5,.5)
        src = LocalChannel.on_edge(m,0,"reset")
        # Every orbit is equally likely, and every block has D/q(O)=1/2 at t=0.
        obs,var = nested_trace(m,src,0,np.random.SeedSequence(46273),128,[2,4],0)
        for k in obs:
            np.testing.assert_allclose(obs[k],.5,atol=1e-14)
            np.testing.assert_allclose(var[k],0.,atol=1e-14)
        t=.4
        pop,coh,_ = multi_replica(m,np.random.SeedSequence(729044),src,4096,4,t)
        draws=pop+coh
        self.assertLess(abs(draws.mean()-np.exp(-2*t)),5*draws.std()/np.sqrt(len(draws)))
