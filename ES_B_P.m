clear; clc; close all;

% ========== 1. Path Configuration ==========
% Option A: Specify a single folder
folder_paths = { ...
"D:\Desktop\test_real"
};

% Option B: Add more folders to the cell array if needed:
% folder_paths = { ...
%     'D:\Folder1_Path', ...
%     'D:\Folder2_Path'  ...
% };

mask_folder = "D:\Desktop\test_real\mask";

% ========== Check Path Validity ==========
for k = 1:length(folder_paths)
    if ~exist(folder_paths{k}, 'dir')
        error('Image folder not found: %s', folder_paths{k});
    end
end
if ~exist(mask_folder, 'dir'), error('Mask folder not found: %s', mask_folder); end

num_folders = length(folder_paths);
% Store results: [Ent_Sha, BRISQUE, PIQE]
summary_data = zeros(num_folders, 3); 

fprintf('Calculating metrics, please wait (Total %d folders)...\n', num_folders);

% ========== 2. Batch Processing Loop ==========
for k = 1:num_folders
    current_img_folder = folder_paths{k};
    
    % Get image list
    file_list = [dir(fullfile(current_img_folder, '*.tif')); ...
                 dir(fullfile(current_img_folder, '*.png')); ...
                 dir(fullfile(current_img_folder, '*.jpg'))];
             
    if isempty(file_list)
        summary_data(k, :) = NaN;
        warning('Folder is empty: %s', current_img_folder);
        continue;
    end
    
    temp_metrics = []; % Buffer for [Ent_Sha, BRISQUE, PIQE]
    
    for i = 1:length(file_list)
        filename = file_list(i).name;
        path_img  = fullfile(current_img_folder, filename);
        path_mask = fullfile(mask_folder, filename);
        
        try
            img = imread(path_img);
            if size(img, 3) == 3, gray = rgb2gray(img); else, gray = img; end
            [h, w] = size(gray);
            
            % --- Metrics Calculation ---
            b_val = brisque(gray); % BRISQUE (Whole Image)
            p_val = piqe(gray);    % PIQE (Whole Image)
            
            e_s = NaN;
            
            % --- Shadow Area Entropy ---
            if exist(path_mask, 'file')
                mask_raw = imread(path_mask);
                m_resized = imresize(mask_raw, [h, w], 'nearest');
                if size(m_resized, 3) > 1, m_resized = m_resized(:,:,1); end
                m_logic = (m_resized > 0);
                
                sha_px = gray(m_logic);
                if ~isempty(sha_px), e_s = entropy(sha_px); end
            end
            
            % Store [Ent_Sha, BRISQUE, PIQE]
            temp_metrics = [temp_metrics; e_s, b_val, p_val];
        catch
            continue;
        end
    end
    
    if ~isempty(temp_metrics)
        summary_data(k, :) = mean(temp_metrics, 1, 'omitnan');
    else
        summary_data(k, :) = NaN;
    end
    fprintf('.'); if mod(k, 5) == 0, fprintf(' [%d/%d]\n', k, num_folders); end
end

% ========== 3. Final Summary Table ==========
header_str = sprintf('%-45s | %-10s | %-10s | %-10s', ...
    'Test Folder Path', 'Ent_Sha', 'BRISQUE', 'PIQE');
sep_str = repmat('-', 1, length(header_str));

fprintf('\n\n%s\n', repmat('=', 1, length(header_str)));
fprintf('%s\n', header_str);
fprintf('%s\n', sep_str);

for k = 1:num_folders
    path_name = folder_paths{k};
    display_path = path_name;
    if length(display_path) > 45, display_path = ['...', display_path(end-41:end)]; end
    
    fprintf('%-45s | %-10.4f | %-10.4f | %-10.4f\n', ...
        display_path, summary_data(k, 1), summary_data(k, 2), summary_data(k, 3));
end
fprintf('%s\n', repmat('=', 1, length(header_str)));

% ========== 4. Metric Explanations ==========
fprintf('\nMetric Description:\n');
fprintf('1. Ent_Sha: Entropy of the shadow region. Higher values suggest more detail preservation.\n');
fprintf('2. BRISQUE/PIQE: No-reference quality metrics. Lower values indicate better quality.\n');
fprintf('3. PIQE Score Scale: [0-20] Excellent, [20-35] Good, [35-50] Fair, [50-80] Poor, [80-100] Bad.\n');