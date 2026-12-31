function [obs, reward, done, logged] = stepFcn(action, logged)
r = bridgeRequest(logged.socket, struct('command', 'step', 'action', double(action(1))));
logged.step = r.step;
logged.meals(end + 1) = r.meal;
logged.time = [logged.time, double(r.time(:)')];
logged.glucose = [logged.glucose, double(r.glucose(:)')];
logged.meal = [logged.meal, double(r.meal_signal(:)')];
logged.insulin_rate = [logged.insulin_rate, double(r.insulin_rate(:)')];

% Score every observed prefix with CRLFal's native causation monitor.
if strcmp(logged.prop, 'suspend_below_70')
    y2 = logged.insulin_rate;
else
    y2 = logged.meal;
end
signal = [logged.time; logged.glucose; y2];
[rUp, ~] = stl_causation_opt('y_1,y_2', formula(logged.prop), signal, 0);
segmentStart = max(1, size(rUp, 2) - numel(r.time) + 1);
segment = rUp(:, segmentStart:end);
segMin = min(segment(:));
reward = -segMin;
done = false;
if r.complete
    logged.robustness = double(r.robustness);
    if r.falsified
        reward = 100000;
        assignin('base', 'APBENCH_CE_FOUND', true);
        assignin('base', 'APBENCH_CE_EPISODE', logged.episode);
        assignin('base', 'APBENCH_CE_ROBUSTNESS', logged.robustness);
    end
    bridgeRequest(logged.socket, struct('command', 'close'));
    logged.socket.close();
    done = true;
end
obs = [double(r.summary(1)), double(r.summary(6)), logged.meals(end), ...
    sum(logged.meals(max(1, numel(logged.meals)-3):end)), sum(logged.meals), ...
    double(r.summary(5)), r.step / 24, segMin, double(r.complete)];
end

function phi = formula(name)
switch name
    case 'hypo_54', phi = 'alw_[0,720](y_1[t] >= 54)';
    case 'hypo_70', phi = 'alw_[0,720](y_1[t] >= 70)';
    case 'hyper_300', phi = 'alw_[0,720](y_1[t] <= 300)';
    case 'prolonged_250_120min', phi = 'alw_[0,600](ev_[0,120](y_1[t] <= 250))';
    case 'recovery_250_to_180_180min'
        phi = ['alw_[0,540]((y_1[t] > 250) -> ' ...
            '((alw_[0,180](1000000 * (1 - y_2[t]) >= 0)) -> ' ...
            '(ev_[0,180](y_1[t] <= 180))))'];
    case 'suspend_below_70'
        phi = 'alw_[0,720]((y_1[t] < 70) -> (y_2[t] <= 1))';
    otherwise, error('Unknown benchmark property: %s', name);
end
end
