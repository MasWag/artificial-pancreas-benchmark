function build_causation_mex(crlfalDir, outDir)
% Build a private CAUMON MEX copy without changing the CRLFal checkout.
root = fullfile(crlfalDir, 'EfficientCausationMonitor', 'Online');
src = fullfile(root, 'src');
inc = fullfile(root, 'include');
obj = fullfile(tempdir, 'apbench-crlfal-mex-obj');
if ~exist(outDir, 'dir'), mkdir(outDir); end
if ~exist(obj, 'dir'), mkdir(obj); end
opts = fullfile(matlabroot, 'bin', 'glnxa64', 'mexopts', 'g++_glnxa64.xml');
custom = fullfile(tempdir, 'apbench-crlfal-mexopts.xml');
txt = fileread(opts);
txt = strrep(txt, 'LINKLIBS="-lstdc++ -Wl,--as-needed', ...
    'LINKLIBS="-Wl,-Bstatic -lstdc++ -Wl,-Bdynamic -Wl,--as-needed');
fid = fopen(custom, 'w'); fwrite(fid, txt); fclose(fid);
names = {'stl_parser','stl_scanner','stl_driver','tools','stl_atom','transducer', ...
    'interval_transducer','update_transducer','interval','robustness','signal','signal_expr'};
objs = cell(size(names));
for k = 1:numel(names)
    mex('-f', custom, '-c', '-DYYDEBUG=1', ['-I' inc], ...
        ['CXXFLAGS=$CXXFLAGS -std=gnu++11'], fullfile(src, [names{k} '.cpp']), '-outdir', obj);
    objs{k} = fullfile(obj, [names{k} '.o']);
end
mex('-f', custom, '-DYYDEBUG=1', ['-I' inc], ...
    ['CXXFLAGS=$CXXFLAGS -std=gnu++11'], fullfile(src, 'stl_causation_opt.cpp'), ...
    objs{:}, '-outdir', outDir, '-output', 'stl_causation_opt');
end
