
import os
import numpy as np
import xarray as xr
from analysis_scripts import utils
from scipy.ndimage import uniform_filter1d
from scipy.stats import f_oneway
from mne.stats import fdr_correction

# Load the units data
subj = 'jazz'
onset = 'targ'
content = 'units'
session = 'j210215-land-003'
v4a_dir = f'{utils.PATH}/{session}'
areas = ['M1-PMd','7A']
results = {}

for t in [2,3,4]:

    filename = f'{session}_{content}_{onset}{t}.nc'
    firing_rates = xr.load_dataarray(os.path.join(v4a_dir, filename))

    if t==2: dirs_tg = [2,3,4,6]
    else: dirs_tg = [[11,15],[9,16],[7,18],[8,13]]

    for area in areas:

        area_idx = firing_rates.units.str.contains(area)
        f_rates = firing_rates.sel(units=area_idx)
        f_rates = xr.apply_ufunc(uniform_filter1d, f_rates, kwargs={'size':50, 'axis':-1})

        lstg = f_rates.trials.values
        directions, _ = utils.group_events(lstg, 'motor')
        f_rates_pre = f_rates.sel(times=slice(0,200)).mean('times')
        f_rates_pre['trials'] = directions
        trial_drs = f_rates_pre.trials

        p_values = []

        for unit in range(f_rates.units.size):

            # Activity of each unit for each movement direction
            groups = [f_rates_pre.isel(units=unit).sel(trials=trial_drs.isin(d))
                        for d in dirs_tg]

            # One-way ANOVA across directions
            _, p = f_oneway(*groups)
            p_values.append(p)

        p_values = np.array(p_values)

        # FDR correction across units
        significant, p_corrected = fdr_correction(p_values, alpha=0.05)
        percentage = significant.mean() * 100

        results[t] = {
            'significant_units': np.where(significant)[0],
            'percentage': percentage,
            'p_values': p_corrected}

        print(f'Area {area}, Target {t-1}: '
              f'{percentage:.1f}% of significant units')