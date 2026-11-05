"""FP32 algebra checks for the opt-in coupled-contact reference."""
import numpy as np
from vertex_lab.solver.coupled_contact import contact_newton, disk
from vertex_lab.solver.runtime import SolverSettings


def main():
    dt = np.float32(.01)
    W = np.eye(3, dtype=np.float32)*np.float32(.1)
    mu = np.array([.5], np.float32)
    force = np.zeros((1,3), np.float32)
    weights = np.zeros_like(force)
    # Cold closing contact: omega_n=2, c_n=W_nn, A_nn=1.01*5*W_nn.
    gap = np.array([-.001,0,0], np.float32)
    out, lam, omega = contact_newton(W,gap,force,weights,mu,dt)
    expected = -4*gap[0]/(np.float32(5.05)*W[0,0])
    np.testing.assert_allclose(out[0,0],expected,rtol=3e-6)
    np.testing.assert_allclose(out, dt*dt*omega*lam, rtol=1e-7)
    # The next FB step must use the stored omega, not re-encode the physical
    # force as lambda with omega=1. Check against the independent scalar solve.
    g = gap[0] + dt*dt*W[0,0]*omega[0,0]*lam[0,0]
    pl = dt*dt*W[0,0]*lam[0,0]
    root = np.hypot(g, pl)
    om = 1-g/root
    c = W[0,0]*(1-pl/root)
    h = -(g+pl-root)+om*g
    delta = (h-om*(gap[0]+dt*dt*W[0,0]*om*lam[0,0]))/(dt*dt*(om*om*W[0,0]+c)*np.float32(1.01))
    second, _, _ = contact_newton(W,gap,lam,omega,mu,dt)
    np.testing.assert_allclose(second[0,0],dt*dt*om*(lam[0,0]+delta),rtol=3e-6)
    assert out.dtype == np.float32 and np.array_equal(out[:,1:],force[:,1:])
    assert np.array_equal(contact_newton(W,-gap,force,weights,mu,dt)[0],force)
    assert np.array_equal(contact_newton(W,gap*0,force,weights,mu,dt)[0],force)
    empty = contact_newton(np.empty((0,0),np.float32),np.empty(0,np.float32),
                           np.empty((0,3),np.float32),np.empty((0,3),np.float32),np.empty(0,np.float32),dt)[0]
    assert empty.shape == (0,3) and empty.dtype == np.float32
    # Two simultaneously closing contacts sharing a bulk response. The cold
    # step is a coupled 2x2 solve, not two independent scalar projections.
    coupled = np.eye(6, dtype=np.float32)
    coupled[0,0], coupled[3,3] = .3, .5
    coupled[0,3] = coupled[3,0] = .12
    gap2 = np.array([-.002,0,0,-.001,0,0], np.float32)
    matrix = 4*coupled[np.ix_([0,3],[0,3])]
    matrix.flat[::3] += np.diag(coupled)[[0,3]]
    matrix.flat[::3] *= np.float32(1.01)
    expected2 = np.linalg.solve(matrix,-4*gap2[[0,3]])
    actual2, _, _ = contact_newton(coupled,gap2,np.zeros((2,3),np.float32),np.zeros((2,3),np.float32),np.ones(2,np.float32),dt)
    np.testing.assert_allclose(actual2[:,0],expected2,rtol=4e-6,atol=1e-9)
    assert np.count_nonzero(actual2[:,1:]) == 0
    values = np.array([[1,3,4],[-1,3,4],[1,0,0]],np.float32)
    with np.errstate(all='raise'):
        disk(values,np.array([.5,.5,.5],np.float32))
    np.testing.assert_allclose(values,[[1,.3,.4],[-1,0,0],[1,0,0]],rtol=1e-6)
    assert not SolverSettings().coupled_contact
    try:
        SolverSettings(coupled_contact=True, linesearch=True)
    except ValueError:
        pass
    else:
        raise AssertionError('FB must not enter AL merit search')
    print('PASS: cold normal analytic step, release, zero/empty rows, disk, FP32, opt-in settings')

if __name__=='__main__':
    main()
