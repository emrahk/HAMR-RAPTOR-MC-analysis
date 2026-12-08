def read_spectrum(dir, D, sane=True, thmin=0, thmax=N_THBINS, phmin=0, phmax=N_PHIBINS, minimal=False):
    global spect, spect_plot, N_THBINS, N_PHIBINS, N_EBINS, NSPECT
    global dlE, lE0, L, L_sy, L_edd, L_err, L_sy_err, te_factor
    global SNE, SEE, SEE0, STABS, STSCATT, SX1,SX2,SX3,SNE0,SB,STHETA,SNSCATT,SNPH, SEE2, SEE02, SEES, SEES2
    global photon_counter_created_total, photon_counter_dumped_total, photon_counter_scattered_total, counter_scattered, mdot_cgs_edd, ldot_cgs_edd
    global th_bin_min, th_bin_max, phi_bin_min, phi_bin_max
    global R_G_CGS, t, mass_density_scale_cpu
    global exists

    #Set variables
    SNE     = 0
    SEE     = 1
    STABS   = 2
    STSCATT = 3
    SX1     = 4
    SX2     = 5
    SX3     = 6
    SNE0    = 7
    SB      = 8
    STHETA  = 9
    SNSCATT = 10
    SNPH    = 11
    SEE0    = 12
    SEE02   = 13
    SEE2    = 14
    SEES    = 15
    SEES2   = 16
    exists  = True

    #Calculate time units
    C_CGS = 2.99792458e10  # Speed of light
    M_SGRA_SOLAR = 1.0e2  # SgrA* in solar masses
    M_SOLAR_CGS = 1.998e33  # Solar mass
    G_CGS = 6.67259e-8  # Gravitational constant
    R_G_CGS = (M_SGRA_SOLAR * M_SOLAR_CGS * G_CGS / (C_CGS * C_CGS))  # Gravitational radius

    #Check if directory exists
    if (sane==True):
        if (os.path.isfile(dir + "/raytrace/spectrum_part_%d" % D)):
            fin = open(dir + "/raytrace/spectrum_part_%d" % D, "rb")
        else:
            print("Spectrum file error at " + str(D) + "!")
            exists=False
            return
    else:
        if (os.path.isfile(dir+"/raytrace/madspectrum_part_%d" % D)):
            fin = open(dir+"/raytrace/madspectrum_part_%d" % D, "rb")
        else:
            print("it is mad!")
            print("Spectrum file error at " + str(D) + "!")
            exists=False
            return

    #Read header file content
    N_THBINS = np.int32(np.fromfile(fin, dtype=np.float32, count=1, sep='')[0])
    N_PHIBINS = np.int32(np.fromfile(fin, dtype=np.float32, count=1, sep='')[0])
    N_EBINS = np.int32(np.fromfile(fin, dtype=np.float32, count=1, sep='')[0])
    NSPECT = np.int32(np.fromfile(fin, dtype=np.float32, count=1, sep='')[0])
    lE0 = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    dlE = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    photon_counter_created_total = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    photon_counter_dumped_total = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    photon_counter_scattered_total = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    counter_scattered = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    mdot_cgs_edd = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    ldot_cgs_edd = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    te_factor = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    t = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    mass_density_scale_cpu = np.fromfile(fin, dtype=np.float32, count=1, sep='')[0]
    trash = np.fromfile(fin, dtype=np.float32, count=5, sep='')[0]

    #Select theta and phi bins
    th_bin_min = thmin
    th_bin_max = thmax
    # print(N_THBINS)
    phi_bin_min = phmin
    phi_bin_max = phmax

    #Calculate opening angle
    dtheta = np.pi/N_THBINS
    dphi = 2.0*np.pi/N_PHIBINS
    domega = 0

    #Calculate correction factor to get inferred bolometric luminosity
    for i in range(th_bin_min, th_bin_max):
        for j in range(phi_bin_min, phi_bin_max):
            theta = (np.float32(i)+0.5)/N_THBINS*np.pi
            domega = domega+np.sin(theta)*dtheta*dphi
    if (th_bin_min==0 and th_bin_max==N_THBINS and phi_bin_min==0 and phi_bin_max==N_PHIBINS):
        corr = 1.0
    else:
        corr = 4.0*np.pi/domega

    #Read spectrum array
    spect = np.fromfile(fin, dtype=np.float64, count=N_THBINS*N_PHIBINS*N_EBINS*NSPECT, sep='')

    #Reshape spectrum array
    spect = spect.reshape((N_THBINS, N_PHIBINS,N_EBINS,NSPECT,),order="C",)
    spect_plot = np.zeros((N_EBINS,NSPECT), dtype=np.float64)

    #Calculate Eddington luminosity
    M_BH = 10
    L_edd = 1.3 * 10 ** 46 * M_BH / (10 ** 8)

    #Normalize from units me*c^2/s erg/s
    spect[:,:,:,SEE] *= (8.187 *10**(-7))
    spect[:,:,:,SEE0] *= (8.187 *10**(-7))
    spect[:,:,:,SEE2] *= (8.187 *10**(-7))*(8.187 *10**(-7))
    spect[:,:,:,SEE02] *= (8.187 *10**(-7))*(8.187 *10**(-7))

    #Calculate plotted spectrum
    spect_plot[:,SEE] = corr*spect[th_bin_min:th_bin_max,phi_bin_min:phi_bin_max,:,SEE].sum(0).sum(0)
    spect_plot[:,SEE0] = corr*spect[th_bin_min:th_bin_max,phi_bin_min:phi_bin_max,:,SEE0].sum(0).sum(0)
    spect_plot[:,SEE2] = corr*corr*spect[th_bin_min:th_bin_max,phi_bin_min:phi_bin_max,:,SEE2].sum(0).sum(0)
    spect_plot[:,SEE02] = corr*corr*spect[th_bin_min:th_bin_max,phi_bin_min:phi_bin_max,:,SEE02].sum(0).sum(0)

    #Calculate measured luminosity summed over all bins converted from me*c^2 to erg
    L = spect_plot[:,SEE].sum()
    L_sy = spect_plot[:,SEE0].sum()
    L_err = np.sqrt(spect_plot[:,SEE2].sum())
    L_sy_err = np.sqrt(spect_plot[:,SEE02].sum())

    #Print luminosity
    if not minimal:
        print("Luminosity:", L/L_edd, "L_edd")

        print("Luminosity_sy:", L_sy/L_edd, "L_edd")
        print("Photons created:", photon_counter_created_total, "(10^6)")
        print("Photons dumped:", photon_counter_dumped_total, "(10^6)")
        print("Photons dumped scattered:", photon_counter_scattered_total, "(10^6)")
        print("Total scatterings:", counter_scattered, "(10^6)")
        print("Mdot:", mdot_cgs_edd, "{M}_{EDD}")
        print("L_HAMR:", ldot_cgs_edd, "L_{EDD}")

# dir = "C:\DATADISKS\TRANS_XRB_LOW_SANE_KHUSHI"
# read_spectrum(dir, 24000)

def read_event(dir, D):
    global event, NPR_P, n_record_photons, jnu, jnu_sy, jnu_compton, jnu_count, wgt_norm
    global startx1, startx2, startx3, _dx1, _dx2, _dx3
    global PX0, PX1, PX2, PX3, PK0, PK1,PK2,PK3,PWT,PE,PX1O,PX2I,PX3I,PTABS,PTSCATT,PNE0,PTHETA0,PB0,PE0,PE0S,PNSCATT

    #Set mnemonics
    PX0=0
    PX1=1
    PX2=2
    PX3=3
    PK0=4
    PK1=5
    PK2=6
    PK3=7
    PWT=8
    PE=9
    PX1I=10
    PX2I=11
    PX3I=12
    PTABS=13
    PTSCATT=14
    PNE0=15
    PTHETA0=16
    PB0=17
    PE0=18
    PE0S=19
    PNSCATT=20

    #Set variables
    M_BH=10
    C_CGS = 2.99792458e10  # Speed of light
    G_CGS = 6.67259e-8  # Gravitational constant
    M_SOLAR_CGS = 1.998e33  # Solar mass
    R_G_CGS = (M_BH * M_SOLAR_CGS * G_CGS / (C_CGS * C_CGS))  # Gravitational radius
    R_GOC_CGS = (R_G_CGS / C_CGS)  # Light-crossing time

    #Read event file
    filename = dir + "/raytrace/record_part_%d" % D

    #Check that event file exists
    if not os.path.isfile(filename):
        raise FileNotFoundError("Event file error: " + filename)

    with open(filename, "rb") as fin:
        # Header contains 10 float32 values
        header = np.fromfile(fin, dtype=np.float64, count=10)
        if header.size != 10:
            raise ValueError("Incomplete event-file header")

        #Set number of variables
        NPR_P = np.int32(header[0])
        total_time= np.float32(header[1])
        wgt_norm= np.float64(header[2])

        # C writes the particle payload using MPI_DOUBLE
        event = np.fromfile(fin, dtype=np.float32)

    #Check if size is consistent with file
    if event.size % NPR_P != 0:
        raise ValueError(
            f"Invalid event payload: read {event.size} values, "
            f"which is not divisible by NPR={NPR_P}"
        )

    #Reshape array
    event = event.reshape((-1, NPR_P), order="C")

    #Calculate number of recorded photons
    n_record_photons= event.shape[0]
    n_scatt_photons=  event[(event[:, PNSCATT].astype(int))>0].shape[0]
    n_scatt=event[:, PNSCATT].sum()

    #Renormalize photon weights
    event[:, PE]*=(8.187 *10**(-7))*wgt_norm
    event[:, PE0]*=(8.187 *10**(-7))*wgt_norm
    event[:, PE0S]*=(8.187 *10**(-7))*wgt_norm
    event[:, PWT]*=(1.0/total_time)

    #Print diagnostics
    print("Number of photons:", n_record_photons)
    print("Number of scattered photons: ",n_scatt_photons)
    print("Number of scatterings", n_scatt)

    #Now calculate emissivity based on initial position of photons
    i = ((event[:, PX1I] - startx1) / _dx1).astype(int)
    j = ((event[:, PX2I] - startx2) / _dx2).astype(int)
    z = ((event[:, PX3I] - startx3) / _dx3).astype(int)

    #Only accept valid indices
    valid = ((i >= 0) & (i < bs1new) &(j >= 0) & (j < bs2new) &(z >= 0) & (z < bs3new))
    valid_compton = ((event[:, PNSCATT]>0) & (i >= 0) & (i < bs1new) &(j >= 0) & (j < bs2new) &(z >= 0) & (z < bs3new))
    valid_sy = ((event[:, PNSCATT]==0) & (i >= 0) & (i < bs1new) &(j >= 0) & (j < bs2new) &(z >= 0) & (z < bs3new))

    #Calculate and print number of photons with valid values
    n_valid = np.count_nonzero(valid)
    n_total = len(valid)
    print(f"Valid photons: {n_valid}/{n_total} ({100*n_valid/n_total:.2f}%)")

    #Allocate memory for emissivities
    jnu=np.zeros((nb,bs1new,bs2new,bs3new),dtype=np.float64)
    jnu_compton=np.zeros((nb,bs1new,bs2new,bs3new),dtype=np.float64)
    jnu_sy=np.zeros((nb,bs1new,bs2new,bs3new),dtype=np.float64)
    jnu_count=np.zeros((nb,bs1new,bs2new,bs3new),dtype=np.float64)

    #Calculate volume element
    sfac=(_dx1*_dx2*_dx3*gdet*R_G_CGS**3).sum(axis=-1, keepdims=True)

    #Calculate emmisivities in erg/s
    np.add.at(jnu_compton[0],(i[valid_compton], j[valid_compton], z[valid_compton]), event[valid_compton, PWT]*(event[valid_compton, PE0S]-event[valid_compton, PE0]))
    jnu_compton[:]= jnu_compton.sum(axis=-1, keepdims=True)/sfac
    np.add.at(jnu_sy[0],(i[valid_sy], j[valid_sy], z[valid_sy]), event[valid_sy, PWT]*event[valid_sy, PE])
    jnu_sy[:]= jnu_sy.sum(axis=-1, keepdims=True)/sfac
    np.add.at(jnu_count[0],(i[valid_sy], j[valid_sy], z[valid_sy]), 1.0)
    np.add.at(jnu[0],(i[valid], j[valid], z[valid]), event[valid, PWT]*event[valid, PE]/R_G_CGS**3)
    #np.add.at(jnu_count[0],(i[valid_compton], j[valid_compton], z[valid_compton]), 1.0)

    #Axisymmetrize
    jnu_count[:]   = jnu_count.sum(axis=-1, keepdims=True)

#Read in event file
# read_event(dir, 29760)
