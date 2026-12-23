%% make_phantom_fieldmaps.m
% S2 (Aliaa): 2D circular phantom, ROI mask, B0 maps, B1+ map.
% Output: phantom_fieldmaps.mat  (share this one file with the team)
%
% CONVENTIONS (tell the team, so everyone's arrays line up):
%   - All maps are N x N, row 1 = TOP of the image (imagesc default)
%   - B0 maps in Hz, B1 map is RELATIVE (1 = nominal), flip angle in degrees
%   - Outside the phantom: PD = 0, B0 = 0, B1 = 0, mask = false
clear; clc; close all;

%% 1) Parameters (Table 1 of the proposal)
N     = 64;        % matrix size (change to 128 for prettier images)
FOV   = 0.20;      % m, just a physical scale; only matters for plotting
Rfrac = 0.90;      % phantom radius as a fraction of half-FOV

FA_nom = 15;       % deg
TR     = 15e-3;    % s
TE     = 7.5e-3;   % s
T1     = 2.5;      % s
T2     = 50e-3;    % s
PD0    = 1;

%% 2) Coordinate grid, normalized so the phantom edge is r = 1
x = linspace(-1, 1, N);          % left -> right
y = linspace( 1, -1, N);         % top -> bottom (so +y is UP in the image)
[X, Y] = meshgrid(x, y);
R = sqrt(X.^2 + Y.^2) / Rfrac;   % R = 1 at phantom edge

%% 3) Phantom + ROI mask
mask = R <= 1;                   % logical ROI mask
PD   = PD0 * double(mask);
T1map = T1 * double(mask);
T2map = T2 * double(mask);

%% 4) B0 maps (Hz)
% (a) near-uniform = optimized shim: small smooth residual, about +-8 Hz
rng(1);                                           % reproducible
smooth = imgaussfilt(randn(N), N/6);              % needs Image Processing Toolbox
smooth = smooth / max(abs(smooth(mask)));         % scale to +-1 inside phantom
dB0_uniform = 8 * smooth .* mask;                 % Hz

% (b) linear gradient: -60 .. +60 Hz along y (top = +60, bottom = -60, like Fig. 4)
dB0_linear = 60 * (Y / Rfrac) .* mask;            % Hz

%% 5) B1+ map (relative, CP-mode): bright centre, peripheral drop, slight tilt
b1_rel = 1.10 - 0.70 * R.^2 ...   % centre-bright, stronger roll-off toward the edge
         + 0.05 * X;              % mild left/right asymmetry
b1_rel = b1_rel .* mask;
FA_map_CP = FA_nom * b1_rel;              % deg, what CP-mode actually delivers

% For the pTx case (Arwa): prescribed uniform flip angle
FA_map_pTx = FA_nom * double(mask);

%% 6) Sanity checks (print these, put them in the report)
phi_lin = 360 * dB0_linear * TR;          % accumulated phase per TR, degrees
fprintf('Linear B0: %.1f to %.1f Hz\n', min(dB0_linear(mask)), max(dB0_linear(mask)));
fprintf('Phase per TR (linear): %.0f to %.0f deg  (exceeds +-180 -> banding expected)\n', ...
        min(phi_lin(mask)), max(phi_lin(mask)));
fprintf('Uniform B0: %.1f to %.1f Hz -> %.0f to %.0f deg per TR\n', ...
        min(dB0_uniform(mask)), max(dB0_uniform(mask)), ...
        360*min(dB0_uniform(mask))*TR, 360*max(dB0_uniform(mask))*TR);
fprintf('B1+ rel: %.2f to %.2f ; CP flip angle %.1f to %.1f deg\n', ...
        min(b1_rel(mask)), max(b1_rel(mask)), ...
        min(FA_map_CP(mask)), max(FA_map_CP(mask)));
% Bands appear where |phi| = 180 deg -> df = +-1/(2*TR) = +-33.3 Hz.
fprintf('Band locations (0:180): df = +-%.1f Hz\n', 1/(2*TR));

%% 7) Plot
figure('Position', [100 100 1100 650]);
subplot(2,3,1); imagesc(PD); axis image off; colorbar; title('PD / phantom');
subplot(2,3,2); imagesc(mask); axis image off; title('ROI mask');
subplot(2,3,3); imagesc(b1_rel, [0 1.2]); axis image off; colorbar; title('B1+ relative (CP)');
subplot(2,3,4); imagesc(dB0_uniform, [-100 100]); axis image off; colorbar; title('\DeltaB0 near-uniform [Hz]');
subplot(2,3,5); imagesc(dB0_linear,  [-100 100]); axis image off; colorbar; title('\DeltaB0 linear [Hz]');
subplot(2,3,6); imagesc(FA_map_CP, [0 20]); axis image off; colorbar; title('CP flip angle [deg]');
colormap(gca, 'parula');
set(findall(gcf,'Type','axes'), 'Colormap', jet);   % jet to match the paper's B0 maps

%% 8) Save everything for the team
params = struct('N',N,'FOV',FOV,'FA_nom',FA_nom,'TR',TR,'TE',TE,'T1',T1,'T2',T2);
save('phantom_fieldmaps.mat', 'params', 'mask', 'PD', 'T1map', 'T2map', ...
     'dB0_uniform', 'dB0_linear', 'b1_rel', 'FA_map_CP', 'FA_map_pTx', 'X', 'Y');
disp('Saved phantom_fieldmaps.mat');
