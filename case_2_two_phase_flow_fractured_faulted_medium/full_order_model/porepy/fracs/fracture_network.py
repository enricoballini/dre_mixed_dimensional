import porepy as pp


def create_fracture_network(fractures, domain, tol=1e-8):
    return pp.FractureNetwork2d(fractures=fractures, domain=domain, tol=tol)
