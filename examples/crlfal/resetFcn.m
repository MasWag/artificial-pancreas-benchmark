function [obs, logged] = resetFcn()
port = str2double(getenv('APBENCH_CRLFAL_PORT'));
socket = java.net.Socket('127.0.0.1', port);
r = bridgeRequest(socket, struct('command', 'reset'));
obs = [r.initial_glucose, r.initial_cgm, zeros(1, 6), 0];
logged = struct('socket', socket, 'episode', r.episode, 'step', 0, ...
    'time', 0, 'glucose', r.initial_glucose, 'meal', 0, 'insulin_rate', 0, ...
    'meals', [], 'robustness', Inf, 'prop', getenv('APBENCH_CRLFAL_PROPERTY'));
end
