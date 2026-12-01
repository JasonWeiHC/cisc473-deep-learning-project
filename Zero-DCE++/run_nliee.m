function run_nliee(low_dir, enhanced_dir, out_csv)
% Score every enhanced image with NLIEE (the metric is MATLAB-only).
%
% 1. git clone https://github.com/zzc-1998/NLIEE
% 2. python evaluate_extension.py ... --save_images
% 3. In MATLAB, cd into the NLIEE folder, addpath to this file's folder, then
%    run_nliee('<abs>/eval_results/images/raw', ...
%              '<abs>/eval_results/images/signal_run1', 'nliee_signal_run1.csv')
files = dir(fullfile(enhanced_dir, '*.png'));
assert(~isempty(files), 'No PNG files in %s', enhanced_dir);
scores = zeros(numel(files), 1);
for k = 1:numel(files)
    low = imread(fullfile(low_dir, files(k).name));
    enhanced = imread(fullfile(enhanced_dir, files(k).name));
    scores(k) = NLIEE_SVR(low, enhanced);   % order as in the repository's demo.m
end
writetable(table({files.name}', scores, 'VariableNames', {'image', 'nliee'}), out_csv);
fprintf('%s: mean NLIEE = %.4f over %d images\n', enhanced_dir, mean(scores), numel(files));
end
