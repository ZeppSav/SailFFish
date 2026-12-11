//--------------------------------------------------------------------------------
//--- Reprojection test: Gaussian gradient field, solenoidal ring, single-component field
//--------------------------------------------------------------------------------

// #include <gtest/gtest.h>
// #include <cmath>
// #include <algorithm>
// #include "VPM3D_ocl.h"

#include <gtest/gtest.h>
#include "SailFFish_Math_Types.h"
#ifdef FFTW
#include "VPM_Solver/VPM3D_cpu.h"
#elif CUFFT
#include "VPM_Solver/VPM3D_cuda.h"
#elif VKFFT
#include "VPM_Solver/VPM3D_ocl.h"
#endif

using namespace SailFFish;

namespace {

struct FieldNorms {Real Max = 0., L2 = 0.;};

// Max and L2 norm of |omega| (ordering of O is irrelevant: [Ox(NNT), Oy(NNT), Oz(NNT)])
FieldNorms Norms(const RVector &O, int NNT)
{
    FieldNorms N;
    for (int i=0; i<NNT; i++){
        const Real m2 = O[i]*O[i] + O[i+NNT]*O[i+NNT] + O[i+2*NNT]*O[i+2*NNT];
        N.Max = std::max(N.Max, std::sqrt(m2));
        N.L2 += m2;
    }
    N.L2 = std::sqrt(N.L2);
    return N;
}

// Max and L2 norm of a scalar field (ordering irrelevant)
FieldNorms Scalar_Norms(const RVector &D)
{
    FieldNorms N;
    for (Real d : D){
        N.Max = std::max(N.Max, std::fabs(d));
        N.L2 += d*d;
    }
    N.L2 = std::sqrt(N.L2);
    return N;
}

// Norms of the difference A - B (both in the same ordering)
FieldNorms Diff_Norms(const RVector &A, const RVector &B, int NNT)
{
    RVector D(3*NNT);
    for (int i=0; i<3*NNT; i++) D[i] = A[i] - B[i];
    return Norms(D, NNT);
}

// omega = grad(phi), phi = Amp*exp(-|x-x0|^2/(2 s^2)). Pure gradient: projection must return zero.
// Peak |omega| = Amp/s*exp(-1/2).
void Gaussian_Gradient(const RVector &xc, const RVector &yc, const RVector &zc,
                       Real x0, Real y0, Real z0, Real s, Real Amp,
                       RVector &Ox, RVector &Oy, RVector &Oz)
{
    const int N = int(xc.size());
    // Ox.assign(N, 0.); Oy.assign(N, 0.); Oz.assign(N, 0.);
    for (int i=0; i<N; i++){
        const Real rx = xc[i]-x0, ry = yc[i]-y0, rz = zc[i]-z0;
        const Real phi = Amp*std::exp(-(rx*rx + ry*ry + rz*rz)/(2.0*s*s));
        Ox[i] = -rx/(s*s)*phi;
        Oy[i] = -ry/(s*s)*phi;
        Oz[i] = -rz/(s*s)*phi;
    }
}

// Analytical div(grad(phi)) = Laplacian(phi) = phi*(r^2/s^4 - 3/s^2) on the grid nodes
void Gaussian_Laplacian(const RVector &xc, const RVector &yc, const RVector &zc,
                        Real x0, Real y0, Real z0, Real s, Real Amp, RVector &L)
{
    const int N = int(xc.size());
    L.assign(N, 0.);
    for (int i=0; i<N; i++){
        const Real rx = xc[i]-x0, ry = yc[i]-y0, rz = zc[i]-z0;
        const Real r2 = rx*rx + ry*ry + rz*rz;
        const Real phi = Amp*std::exp(-r2/(2.0*s*s));
        L[i] = phi*(r2/(s*s*s*s) - 3.0/(s*s));
    }
}

// omega = (phi, 0, 0). Neither solenoidal nor a gradient: div(omega) is a dipole, so F decays ~1/r^2
// and is non-zero at the domain boundary (exposes ringing from differentiating F spectrally).
void Gaussian_Component(const RVector &xc, const RVector &yc, const RVector &zc,
                        Real x0, Real y0, Real z0, Real s, Real Amp,
                        RVector &Ox, RVector &Oy, RVector &Oz)
{
    const int N = int(xc.size());
    Ox.assign(N, 0.); Oy.assign(N, 0.); Oz.assign(N, 0.);
    for (int i=0; i<N; i++){
        const Real rx = xc[i]-x0, ry = yc[i]-y0, rz = zc[i]-z0;
        Ox[i] = Amp*std::exp(-(rx*rx + ry*ry + rz*rz)/(2.0*s*s));
    }
}

}

TEST(SailFFish_VPM_Tests, Reprojection)
{
    //--- Solver setup: identical to Vortex_Ring_Evolution (same VPM_Input, grid, kernel)
    SailFFish::VPM_Input I;

    // Specify grid parameters (Test case 1- Cocle et al. doi 10.1016/j.jcp.2007.10.010 )
    I.GridDef = SailFFish::BLOCKS;      // Block-style structuring is necessary for GPU tests
    I.H_Grid = 0.05;                    // Grid size
    I.BX = 4;                           // Block grid dims
    I.BY = 4;
    I.BZ = 4;
    I.iBX0 = -14;                        // Initial block indices
    I.iBY0 = -14;
    I.iBZ0 = -14;
    I.NBX = 28;                          // Number of blocks
    I.NBY = 28;
    I.NBZ = 28;
    // dim3 G;

    //---
    //--- Simulation parameters
    //---

    I.SolverMap = SailFFish::M4D;       // Mapping scheme used within solver for mapping Lagrangian-Eulerian grids
    I.RemeshMap = SailFFish::M4D;       // Mapping scheme used within solver for remeshing
    I.FDOrder = SailFFish::CD8;         // Order of finite difference calculations on the grid
    I.NRemesh = 5;                      // Remeshing frequency
    I.DivFilt = true;                   // Is divergence filtering being carried out?
    I.NReproject = 5;                   // Reprojection frequency

    // // Trial reprojection
    // I.DivFilt = true;
    // I.NReproject = 100;                   // Reprojection frequency

    // I.MagFiltFac = 1.0e-5;
    I.MagFiltFac = 0;                   // Magnitude filtering factor
    // I.Turb = SailFFish::LAM;            // Turbulence model
    // I.Turb = SailFFish::RVM2;           // Turbulence model
    // I.C_smag = 2.5e-2;                  // Smagorisnky parameter
    I.KinVisc = 1.0;                    // Kinematic viscosity of fluid
    I.Rho = 1.0;                        // Density of fluid
    I.Integrator = SailFFish::LSRK4;    // Time integration scheme

    // //--- Parameters of vortex ring
    // Real R = 1.0;                       // Ring radius
    // Real Rey = 5500;                    // Ring vorticity Reynolds number
    // Real Coresize = 0.4131;             // Ring coresize
    // Real t0 = R*R/(Rey*I.KinVisc);      // Ring charactersistic time
    // I.dT = 0.01*t0;                     // Timestep size
    // RVector PhaseShift(24,0);           // Random phase shifts of different modes

    // //--- Background shear field:
    // Real Gamma  = Rey*I.KinVisc;                        // Ring circulation
    // Real U_Ring = Gamma/(4.0*M_PI*R)*(log(8.0*R/Coresize) - 0.558);   // Self-induced speed, Gaussian core (~1050)

    // // Self-induced speed, of vortex, can select a much smaller grid
    // I.Shear.Profile  = SailFFish::SHEAR_UNIFORM;
    // I.Shear.Z_Ref    = 0.0;                             // Ring centre
    // I.Shear.U_Const[0] = -U_Ring;       // Co-moving frame: ring stays centred in x

    // // Linear shear in x, varying in z, zero shear velocity at ring centre
    // I.Shear.Profile  = SailFFish::SHEAR_LINEAR;
    // I.Shear.Z_Ref    = 0.0;                             // Ring centre
    // I.Shear.U_Ref    = -U_Ring;                         // Co-moving frame: ring stays centred in x
    // I.Shear.Gradient = 0.04*Gamma/(R*R);                // dU/dz = 220,  G*R/U_Ring ~ 0.21
    // I.Shear.Dir      = 0.0;                             // Shear velocity along x (ring axis)

    //--- Output parameters
    // I.NExp = 100;                  // Frequency of export of visualisation
    // I.Debug = true;                 // Debugging output of solver
    // I.Log = true;                   // Logging output
    I.OutputFolder = "SailFFish_VPM_Divergence"; // Output directory (will be created)

    // --- VPM solver
    #ifdef FFTW
        auto VPM = std::make_unique<SailFFish::VPM3D_cpu>(SailFFish::STAGGERED, SailFFish::HEJ_G8);
    #elif CUFFT
        auto VPM = std::make_unique<SailFFish::VPM3D_cuda>(SailFFish::STAGGERED, SailFFish::HEJ_G8);
    #elif VKFFT
        auto VPM = std::make_unique<SailFFish::VPM3D_ocl>(SailFFish::STAGGERED, SailFFish::HEJ_G8);
    #endif

    ASSERT_EQ(VPM->Setup_VPM(&I), SailFFish::NoError);

    int NNT;
    VPM->Retrieve_Grid_Size(NNT);
    ASSERT_GT(NNT, 0);
    RVector xc(NNT), yc(NNT), zc(NNT), Ox(NNT,0), Oy(NNT,0), Oz(NNT,0), Oin, Oout, Din, Dout, Lap;
    VPM->Retrieve_Grid_Positions(xc, yc, zc);

    const Real H = I.H_Grid;            // <- grid spacing of the ring test

    // //--- Case 1: pure gradient. Correct projection -> ~0. Sign error -> ~2x input.
    // const auto [xmin, xmax] = std::minmax_element(xc.begin(), xc.end());
    // const auto [ymin, ymax] = std::minmax_element(yc.begin(), yc.end());
    // const auto [zmin, zmax] = std::minmax_element(zc.begin(), zc.end());
    // const Real x0 = 0.5*(*xmin + *xmax), y0 = 0.5*(*ymin + *ymax), z0 = 0.5*(*zmin + *zmax);
    // const Real HalfWidth = 0.5*std::min({*xmax - *xmin, *ymax - *ymin, *zmax - *zmin});
    // const Real s = HalfWidth/4.5;       // Clearance 4.5 s (small margin over 4 s)
    // std::cout << "Blob width s = " << s << " (= " << s/H << " H)" << std::endl;
    // ASSERT_GT(s, 3.0*H);                // Below ~3H the blob is not resolved and the test measures discretisation error
    // const Real Amp = s*std::exp(0.5);   // Peak |grad(phi)| = 1
    // Gaussian_Gradient(xc, yc, zc, 0., 0., 0., s, Amp, Ox, Oy, Oz);
    // Gaussian_Laplacian(xc, yc, zc, 0., 0., 0., s, Amp, Lap);
    // VPM->Set_Input_Arrays(Ox, Oy, Oz);
    // VPM->Generate_VTK();                            // To inspect vorticity
    // VPM->Get_Vorticity(Oin);                        // To have vorticity grid pre divergence filtering
    // VPM->Get_Spectral_Divergence(Din);              // Extracts value of spectral divergence after calcluating it on the GPU and stores it in Din array
    // VPM->Export_Spectral_Divergence("_Grad_Pre");   // Exports value of divergence on grid (Omega variable) using the spectral approach to calculate divergence
    // VPM->Reproject_Particle_Set_Spectral();         // Carries out removal of divergence.
    // VPM->Get_Vorticity(Oout);
    // VPM->Get_Spectral_Divergence(Dout);
    // VPM->Export_Spectral_Divergence("_Grad_Post");
    // const FieldNorms N1i = Norms(Oin, NNT), N1o = Norms(Oout, NNT);
    // const FieldNorms D1i = Scalar_Norms(Din), D1o = Scalar_Norms(Dout), L1 = Scalar_Norms(Lap);
    // std::cout << "Case 1 (grad phi): |w|max in/out = " << N1i.Max << " / " << N1o.Max << ", L2 ratio = " << N1o.L2/N1i.L2 << std::endl;
    // std::cout << "Case 1 (grad phi): |div|max analytical / spectral in / spectral out = "
    //           << L1.Max << " / " << D1i.Max << " / " << D1o.Max << std::endl;
    // EXPECT_LT(std::fabs(D1i.Max/L1.Max - 1.0), 1e-2);     // Spectral divergence operator and normalisation correct
    // EXPECT_LT(D1o.L2/D1i.L2, 1e-2);                       // Projection removes divergence (spectral measure)
    // EXPECT_LT(N1o.L2/N1i.L2, 1e-2);                       // Projection removes gradient field

    // //--- Case 2: solenoidal ring. Projection must leave it unchanged (idempotence).
    // RVector Px(NNT), Py(NNT), Pz(NNT);
    // VPM->Retrieve_Grid_Positions(Px,Py,Pz);
    // RVector PhaseShift(24,0);           // Random phase shifts of different modes
    // Real Coresize = 0.4131;             // Ring coresize
    // Real R = 1.0;
    // Real Rey = 5500;
    // Real Eps = 0.0;
    // Parallel_Kernel(NNT) {KER_Perturbed_Vortex_Ring(Px[i],Py[i],Pz[i],Ox[i],Oy[i],Oz[i],PhaseShift,R,Coresize,Rey,I.KinVisc,Eps);}
    // VPM->Set_Input_Arrays(Ox,Oy,Oz);
    // VPM->Generate_VTK();                            // To inspect vorticity
    // VPM->Get_Vorticity(Oin);
    // VPM->Get_Spectral_Divergence(Din);
    // VPM->Export_Spectral_Divergence("_Grad_Pre");   // Exports value of divergence on grid (Omega variable) using the spectral approach to calculate divergence
    // VPM->Reproject_Particle_Set_Spectral();
    // VPM->Get_Vorticity(Oout);
    // VPM->Get_Spectral_Divergence(Dout);
    // VPM->Export_Spectral_Divergence("_Grad_Post");   // Exports value of divergence on grid (Omega variable) using the spectral approach to calculate divergence
    // const FieldNorms N2i = Norms(Oin, NNT), N2d = Diff_Norms(Oout, Oin, NNT);
    // const FieldNorms D2i = Scalar_Norms(Din), D2o = Scalar_Norms(Dout);
    // std::cout << "Case 2 (ring): relative change L2 = " << N2d.L2/N2i.L2 << ", max = " << N2d.Max/N2i.Max << std::endl;
    // std::cout << "Case 2 (ring): |div|max spectral in / out = " << D2i.Max << " / " << D2o.Max
    //           << " (relative to |w|max/H: " << D2i.Max*H/N2i.Max << " / " << D2o.Max*H/N2i.Max << ")" << std::endl;
    // EXPECT_LT(N2d.L2/N2i.L2, 1e-2);
    // EXPECT_LT(D2o.Max, D2i.Max + 1e-12*N2i.Max/H);        // Projection must not increase divergence

    //--- Case 3: single component (inspect in ParaView: divergence after projection, ringing at domain boundary)
    const Real s = 5.0*H;           // Gaussian width: well resolved, negligible content near Nyquist
    const Real Amp = s*std::exp(0.5);   // Peak |grad(phi)| = 1
    Gaussian_Component(xc, yc, zc, 0., 0., 0., s, 1.0, Ox, Oy, Oz);
    VPM->Set_Input_Arrays(Ox, Oy, Oz);
    VPM->Generate_VTK();                            // To inspect vorticity
    VPM->Get_Spectral_Divergence(Din);
    VPM->Export_Spectral_Divergence("_Comp_Pre");
    VPM->Reproject_Particle_Set_Spectral();
    VPM->Get_Spectral_Divergence(Dout);
    VPM->Export_Spectral_Divergence("_Comp_Post");
    const FieldNorms D3i = Scalar_Norms(Din), D3o = Scalar_Norms(Dout);
    std::cout << "Case 3 (component): |div|max spectral in / out = " << D3i.Max << " / " << D3o.Max << std::endl;
    EXPECT_LT(D3o.L2/D3i.L2, 1e-2);

    // delete VPM;
}
