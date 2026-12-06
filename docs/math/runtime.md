# Dynamic state transitions

For integration step duration $h$, physical prior position $x^n$, velocity $v^n$, mass $m_i$, gravity $g$ and external force $f_i$, active vertices use

$$y_i=x_i^n+h v_i^n+h^2(g+f_i/m_i).$$

Prescribed vertices use the supplied target $p_i$ in place of $y_i$ while
preserving $x^n$. The dual-state solver maintains a trial and an anchor. The
physical prior and inertial target remain fixed within the time step. With
committed positions $x^{n+1}$, the final velocity is $(x^{n+1}-x^n)/h$.

See [membrane tangent](membrane-tangent.md) for material response,
[contact complementarity](fb-physical-force.md) for force and slip, and
[DAT](dual-state-dat.md) for geometric truncation.
