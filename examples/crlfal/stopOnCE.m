function stop = stopOnCE(~)
stop = evalin('base', 'exist(''APBENCH_CE_FOUND'', ''var'') && APBENCH_CE_FOUND');
end
