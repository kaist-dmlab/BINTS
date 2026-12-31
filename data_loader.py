import numpy as np
import pandas as pd
import os
from collections import deque

import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def linear_regression_fit(n, x):
    y = - 1 / (n+1) * (x-1) + 1
    return y

def exponential_regression_fit(n, x):
    y = np.exp(-(x-1))
    return y

def _shortest_hop_distances(adjacency_matrix, max_hops):
    """Unweighted shortest distances on the original graph (unreachable: -1)."""
    adjacency = np.asarray(adjacency_matrix)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency_matrix must be square")
    if max_hops < 0:
        raise ValueError("max_hops must be nonnegative")

    neighbors = [np.flatnonzero(row) for row in adjacency]
    distances = np.full(adjacency.shape, -1, dtype=np.int64)
    for source in range(len(adjacency)):
        distances[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            distance = distances[source, node]
            if distance >= max_hops:
                continue
            for neighbor in neighbors[node]:
                if distances[source, neighbor] == -1:
                    distances[source, neighbor] = distance + 1
                    queue.append(neighbor)
    return distances


def k_hop_matrix(adjacency_matrix, max_hops):
    """Binary reachability within max_hops, including self-loops."""
    return (_shortest_hop_distances(adjacency_matrix, max_hops) >= 0).astype(np.float32)


def _augment_k_hop_matrix(adjacency_matrix, max_hops):
    """Weight new connections by shortest hop distance, without modifying input."""
    distances = _shortest_hop_distances(adjacency_matrix, max_hops)
    result = adjacency_matrix.clone()
    for hop in range(1, max_hops + 1):
        new_edges = torch.as_tensor(distances == hop, device=result.device)
        result[new_edges & (result == 0)] = exponential_regression_fit(max_hops, hop)
    result.fill_diagonal_(1)
    return result


# Generated training sequences for use in the model.
def _create_sequences(values, len_lookback, len_forecast, stride=1):
    tensor_x = []
    tensor_y = []
    values = torch.from_numpy(values).float()
    for i in range(0, len(values) - len_lookback - len_forecast + 1, stride):
        tensor_x.append(values[i : i + len_lookback])
        tensor_y.append(values[i + len_lookback : i + len_lookback + len_forecast])
   
    return torch.stack(tensor_x), torch.stack(tensor_y)

def _reshape_for_normalization(value):
    days, timestamp, dim = value.size()
    value_2d = value.reshape(days*timestamp, dim)
    return value_2d

def _reshape_for_restore(value, cycle):
    hours_per_day = cycle
    days_time, dim = value.shape[0], value.shape[1]
    days = days_time // hours_per_day
    value = value.reshape(days, hours_per_day, dim)
    return value

def _get_time_features(start_date, end_date):
    start_date = start_date
    end_date = end_date
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Make dataframe for time features
    df_stamp = pd.DataFrame()
    df_stamp['date'] = pd.to_datetime(date_range.date)
    df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
    df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
    df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
    df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
    df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
    df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
    df_stamp = df_stamp.drop(columns=['date']).values
    return df_stamp

def _chronological_split(n_days, lookback, forecast, test_ratio, train_ratio):
    """Split days first, so train and validation forecast targets are disjoint."""
    if lookback <= 0 or forecast <= 0:
        raise ValueError("lookback and forecast must be positive")
    if not (0 < train_ratio < 1 and 0 < test_ratio < 1):
        raise ValueError("train_ratio and test_ratio must be in (0, 1)")
    test_start = n_days - int(n_days * test_ratio)
    validation_start = int(test_start * train_ratio)
    if (validation_start < lookback + forecast
            or test_start - validation_start < forecast
            or n_days - test_start < lookback + forecast):
        raise ValueError("not enough days for disjoint training, validation and test windows")
    # The first validation window may use previous training days as context,
    # but its entire forecast target must be in the validation period.
    train_size = validation_start - lookback - forecast + 1
    val_window_start = validation_start - lookback
    return test_start, validation_start, train_size, val_window_start


def _scale_days(tensor, test_start, validation_start, cycle):
    """Fit normalization on training days only; retain the existing test slice."""
    if tensor.ndim != 3 or tensor.shape[1] != cycle:
        raise ValueError("tensor must have shape (days, cycle, features)")
    scaler = StandardScaler()
    scaler.fit(_reshape_for_normalization(tensor[:validation_start]))
    pretest = scaler.transform(_reshape_for_normalization(tensor[:test_start]))
    test = scaler.transform(_reshape_for_normalization(tensor[test_start:]))
    return _reshape_for_restore(pretest, cycle), _reshape_for_restore(test, cycle)


def _make_windowing_and_loader(dataset, model, batch_size, tensor, seq_day, pred_day, test_ratio, train_ratio, cycle):
    lookback_window = seq_day
    forecasting_window = pred_day
    test_start_index, validation_start, train_size, val_window_start = _chronological_split(
        len(tensor), lookback_window, forecasting_window, test_ratio, train_ratio
    )
    scaled_ts_train, scaled_ts_test = _scale_days(
        tensor, test_start_index, validation_start, cycle
    )

    ts_train_x, ts_train_y = _create_sequences(scaled_ts_train, lookback_window, forecasting_window)
    ts_test_x, ts_test_y = _create_sequences(scaled_ts_test, lookback_window, forecasting_window)

    ts_train_x_reshaped = ts_train_x.reshape(ts_train_x.size(0), ts_train_x.size(1)*ts_train_x.size(2), ts_train_x.size(3))
    ts_train_y_reshaped = ts_train_y.reshape(ts_train_y.size(0), ts_train_y.size(1)*ts_train_y.size(2), ts_train_y.size(3))
    ts_test_x_reshaped = ts_test_x.reshape(ts_test_x.size(0), ts_test_x.size(1)*ts_test_x.size(2), ts_test_x.size(3))
    ts_test_y_reshaped = ts_test_y.reshape(ts_test_y.size(0), ts_test_y.size(1)*ts_test_y.size(2), ts_test_y.size(3))

    # Split the data into training and validation sets
    train_input = ts_train_x_reshaped[:train_size]
    train_target = ts_train_y_reshaped[:train_size]
    
    val_input = ts_train_x_reshaped[val_window_start:]
    val_target = ts_train_y_reshaped[val_window_start:]

    if model in ['Autoformer', 'TimesNet', 'Informer', 'Reformer']:
        if dataset == 'nyc':
            start_date = '2021-01-01'
            end_date = '2023-12-31'
        elif dataset == 'covid':
            start_date = '2020-01-20'
            end_date = '2023-08-31'
        elif dataset == 'nyc_covid':
            start_date = '2020-03-01'
            end_date = '2023-12-31'
        elif dataset == 'busan_new':
            start_date = '2021-01-01'
            end_date = '2023-12-31'
        elif dataset == 'daegu_new':
            start_date = '2021-01-01'
            end_date = '2023-12-31'              
        elif dataset == 'seoul_new':
            start_date = '2022-01-01'
            end_date = '2023-12-31'
        else:
            start_date = '2022-01-01'
            end_date = '2022-12-31'
        data_stamp = _get_time_features(start_date, end_date)

        seq_train_mark = data_stamp[:test_start_index]
        seq_test_mark = data_stamp[test_start_index:]    
        mark_scaler = StandardScaler().fit(seq_train_mark[:validation_start])
        seq_train_mark = mark_scaler.transform(seq_train_mark)
        seq_test_mark = mark_scaler.transform(seq_test_mark)
        train_x_mark, train_y_mark = _create_sequences(seq_train_mark, lookback_window, forecasting_window)
        test_x_mark, test_y_mark = _create_sequences(seq_test_mark, lookback_window, forecasting_window)

        train_x_mark = train_x_mark.repeat(1, cycle, 1)
        train_y_mark = train_y_mark.repeat(1, cycle, 1)
        test_x_mark = test_x_mark.repeat(1, cycle, 1)
        test_y_mark = test_y_mark.repeat(1, cycle, 1)

        train_input_mark = train_x_mark[:train_size]
        train_target_mark = train_y_mark[:train_size]
        val_input_mark = train_x_mark[val_window_start:]
        val_target_mark = train_y_mark[val_window_start:]

        train_dataset = TensorDataset(train_input, train_target, train_input_mark, train_target_mark)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataset = TensorDataset(val_input, val_target, val_input_mark, val_target_mark)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        test_dataset = TensorDataset(ts_test_x_reshaped, ts_test_y_reshaped, test_x_mark, test_y_mark)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)        
    
    else:
        train_dataset = TensorDataset(train_input, train_target)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataset = TensorDataset(val_input, val_target)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        test_dataset = TensorDataset(ts_test_x_reshaped)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, val_loader, ts_test_y


def _make_loader(batch_size, ts_latent_tensor, od_latent_tensor, complex_tensor, seq_day, pred_day, test_ratio, cycle, train_ratio):
    lookback_window = seq_day
    forecasting_window = pred_day
    if not (len(ts_latent_tensor) == len(od_latent_tensor) == len(complex_tensor)):
        raise ValueError("modalities must share the same day axis")
    test_start_index, validation_start, train_size, val_window_start = _chronological_split(
        len(ts_latent_tensor), lookback_window, forecasting_window, test_ratio, train_ratio
    )
    scaled_ts_train, scaled_ts_test = _scale_days(
        ts_latent_tensor, test_start_index, validation_start, cycle
    )
    scaled_od_train, scaled_od_test = _scale_days(
        od_latent_tensor, test_start_index, validation_start, cycle
    )
    scaled_complex_train, scaled_complex_test = _scale_days(
        complex_tensor, test_start_index, validation_start, cycle
    )

    ts_train_x, ts_train_y = _create_sequences(scaled_ts_train, lookback_window, forecasting_window)
    od_train_x, od_train_y = _create_sequences(scaled_od_train, lookback_window, forecasting_window)
    complex_train_x, complex_train_y = _create_sequences(scaled_complex_train, lookback_window, forecasting_window)
    
    ts_test_x, ts_test_y = _create_sequences(scaled_ts_test, lookback_window, forecasting_window)
    od_test_x, od_test_y = _create_sequences(scaled_od_test, lookback_window, forecasting_window)
    complex_test_x, complex_test_y = _create_sequences(scaled_complex_test, lookback_window, forecasting_window)


    # Create Validation Dataset
    timeseries_train_x, timeseries_train_y = ts_train_x[:train_size], ts_train_y[:train_size]
    origindestin_train_x, origindestin_train_y = od_train_x[:train_size], od_train_y[:train_size]
    com_train_x, com_train_y = complex_train_x[:train_size], complex_train_y[:train_size]
    
    ts_val_x, ts_val_y = ts_train_x[val_window_start:], ts_train_y[val_window_start:]
    od_val_x, od_val_y = od_train_x[val_window_start:], od_train_y[val_window_start:]
    com_valid_x, com_valid_y = complex_train_x[val_window_start:], complex_train_y[val_window_start:]

    # Create a PyTorch Dataset
    train_dataset = TensorDataset(timeseries_train_x, origindestin_train_x, com_train_x, com_train_y)

    # Create a PyTorch Dataset
    test_dataset = TensorDataset(ts_test_x, od_test_x, complex_test_x, complex_test_y)
    
    # Create a PyTorch Dataset
    valid_dataset = TensorDataset(ts_val_x, od_val_x, com_valid_x, com_valid_y)

    # Create test DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, valid_loader, complex_train_y, complex_test_y


def load_datasets(dataset, khop=0):
    # Dataset directory
    ADJ_DIR = "/datasets/adj_matrix/"
    if dataset == "seoul":
        ADJ_FILE = "seoul_adj_matrix_with_diag_1.npy"
        TS_DIR = "/datasets/seoul_node_npy_dataset/"
        OD_DIR = "/datasets/seoul_npy_dataset_233_by_233/"

        # Origin-Destination Data
        od_datasets  = sorted([f for f in os.listdir(f'{OD_DIR}') if os.path.isdir(os.path.join(f'{OD_DIR}', f))])

        od_stacks = []
        for month in od_datasets:
            od_files = sorted([f for f in os.listdir(f'{OD_DIR}/{month}') if os.path.isfile(os.path.join(f'{OD_DIR}/{month}', f))])
            for npy in od_files:
                node_feature_data = torch.tensor(np.load(f'{OD_DIR}{month}/' + npy), dtype=torch.float32)
                node_feature_data = np.transpose(np.array(node_feature_data), (2, 0, 1))
                od_stacks.append(node_feature_data)
        od_tensors = torch.Tensor(np.stack(od_stacks))
    
    elif dataset == "seoul_new":
        ADJ_FILE = "seoul_adj_matrix_with_diag_1_128.npy"
        TS_DIR = "/datasets/seoul_node_npy_dataset_new/"
        OD_DIR = "/datasets/seoul_npy_dataset_new/"

        # Origin-Destination Data
        od_datasets  = sorted([f for f in os.listdir(f'{OD_DIR}') if os.path.isdir(os.path.join(f'{OD_DIR}', f))])

        od_stacks = []
        for month in od_datasets:
            od_files = sorted([f for f in os.listdir(f'{OD_DIR}/{month}') if os.path.isfile(os.path.join(f'{OD_DIR}/{month}', f))])
            for npy in od_files:
                node_feature_data = torch.tensor(np.load(f'{OD_DIR}{month}/' + npy), dtype=torch.float32)
                node_feature_data = np.transpose(np.array(node_feature_data), (2, 0, 1))
                od_stacks.append(node_feature_data)
        od_tensors = torch.Tensor(np.stack(od_stacks))
         
    else:
        if dataset == "busan":
            ADJ_FILE = "busan_adj_matrix_with_diag_1.npy"
            TS_DIR = "/datasets/2022_busan_node_npy_dataset/"
            OD_DIR = "/datasets/2022_busan_npy_dataset_103_by_103/"
        elif dataset == "busan_new":
            ADJ_FILE = "busan_adj_matrix_with_diag_1_60.npy"
            TS_DIR = "/datasets/busan_node_npy_dataset_new/"
            OD_DIR = "/datasets/busan_od_npy_dataset_new/"
        elif dataset == "daegu":
            ADJ_FILE = "daegu_adj_matrix_with_diag_1.npy"
            TS_DIR = "/datasets/2022_daegu_node_npy_dataset/"
            OD_DIR = "/datasets/2022_daegu_npy_dataset_85_by_85/"
        elif dataset == "daegu_new":
            ADJ_FILE = "daegu_adj_matrix_with_diag_1_61.npy"
            TS_DIR = "/datasets/daegu_node_npy_dataset_new/"
            OD_DIR = "/datasets/daegu_od_npy_dataset_new/"            
        elif dataset == "covid":
            ADJ_FILE = "nationwide_adj_matrix_with_diag_1.npy"
            TS_DIR = "/datasets/nationwide_node_npy_dataset/"
            OD_DIR = "/datasets/nationwide_npy_dataset/"
        elif dataset == "nyc":
            ADJ_FILE = "nyc_taxi_matrix_with_diag_1.npy"
            TS_DIR = "/datasets/nyc_node_npy_dataset/"
            OD_DIR = "/datasets/nyc_od_npy_dataset/"
        elif dataset == "nyc_covid":
            ADJ_FILE = "nyc_covid_matrix_with_diag_1.npy"
            TS_DIR = "/datasets/nyc_covid_node_npy_dataset/"
            OD_DIR = "/datasets/nyc_covid_od_npy_dataset/"
        
        # Origin-Destination Data
        od_datasets  = sorted([f for f in os.listdir(f'{OD_DIR}') if os.path.isfile(os.path.join(f'{OD_DIR}', f))])

        od_stacks = []
        for npy in od_datasets:
            node_feature_data = torch.tensor(np.load(OD_DIR + npy), dtype=torch.float32)
            node_feature_data = np.transpose(np.array(node_feature_data), (2, 0, 1))
            od_stacks.append(node_feature_data)
        od_tensors = torch.Tensor(np.stack(od_stacks))
        
    # Topology Data
    graph_adjacency_matrix = torch.tensor(np.load(ADJ_DIR + ADJ_FILE), dtype=torch.float32)
    if khop > 0:
        graph_adjacency_matrix = _augment_k_hop_matrix(graph_adjacency_matrix, khop)

    # Node Feature TS Data
    ts_datasets  = sorted([f for f in os.listdir(f'{TS_DIR}') if os.path.isfile(os.path.join(f'{TS_DIR}', f))])

    ts_stacks = []
    for npy in ts_datasets:
        time_series_data = torch.tensor(np.load(TS_DIR + npy), dtype=torch.float32)
        time_series_data = np.transpose(np.array(time_series_data), (1, 0, 2))
        ts_stacks.append(time_series_data)
    ts_tensors = torch.tensor(np.stack(ts_stacks))

    ts_tensors_3d = ts_tensors.reshape(ts_tensors.size(0), ts_tensors.size(1), ts_tensors.size(2)*ts_tensors.size(3))
    od_tensors_3d = od_tensors.reshape(od_tensors.size(0), od_tensors.size(1), od_tensors.size(2)*od_tensors.size(3))
    
    # Multi-Modal Concat (High-dim)
    complex_3d = torch.cat((ts_tensors_3d, od_tensors_3d), dim=-1)

    return ts_tensors_3d, od_tensors_3d, complex_3d, graph_adjacency_matrix
