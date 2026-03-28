import NMF
from save_and_plot import create_report, format_latex
from openpyxl import load_workbook
import numpy as np
import os


name_workbook = 'Results_NPG.xlsx'

def clear_report_content(sheet):
    if os.path.exists(name_workbook):
        workbook = load_workbook(name_workbook)
        if sheet in workbook.sheetnames:
            worksheet = workbook[sheet]
            for row in worksheet.iter_rows():
                for cell in row:
                    cell.value = None
        workbook.save(name_workbook)

def find_min_value(results):
    f_min = np.inf
    for history_values in results.values():
        f_min = min(f_min, min(history_values["obj"]))
    return f_min

def prepare_report(size, row, col, seed, seeds, results, name_instance, name, parameters, name_workbook, all_results):
    avg_results = {}
    avg_iteration = {}
    if seed != seeds[0]:
        combined_results = all_results[size]
    else:
        combined_results = {}
    opt = find_min_value(results)
    for k, history_values in results.items():
        if k not in combined_results:
            combined_results[k] = {"res":[history_values["res"][-1]], "obj":[history_values["obj"][-1] - opt], "time":[history_values["time"][-1]],
                                        "iteration": [len(history_values["res"])]}
            if "lasso" in name:
                combined_results[k]["mse"] = [history_values["mse"][-1]]

        else:
            combined_results[k]["res"].append(history_values["res"][-1])
            combined_results[k]["obj"].append(history_values["obj"][-1] - opt) 
            combined_results[k]["time"].append(history_values["time"][-1]) 
            combined_results[k]["iteration"].append(len(history_values["res"]))
            if "lasso" in name:
                combined_results[k]["mse"].append(history_values["mse"][-1])
        if seed == seeds[-1]:
            avg_iteration[k] = np.mean(combined_results[k]["iteration"])
            avg_results[k] = { "res":[np.mean(combined_results[k]["res"])], "obj":[np.mean(combined_results[k]["obj"])], 
                                "time":[np.mean(combined_results[k]["time"])] }
            if "lasso" in name: 
                avg_results[k]["mse"] = [np.mean(combined_results[k]["mse"])]
    if seed == seeds[0]:
        all_results[size] = combined_results
    create_report(results, name, (row, col), parameters, name_workbook)
    if seed == seeds[-1]:
        parameters["seed"] = "Average of all dataset."
        parameters["additional_info"] = ""
        create_report(avg_results, name, (row + len(results)+4, col), parameters, name_workbook, with_fopt=False, avg_ite=avg_iteration)
        format_latex(avg_results, name, with_fopt=False ,avg_ite=avg_iteration)


def experiment_nmf():
    clear_report_content("nmf")
    seeds = [1,2,3,4,5,6,7,8,9,10]
    size = [(2000, 20, 3000, 3000), (3000, 20, 2000, 4000), (3000, 20, 3000, 4000), (2000, 30, 3000, 5000), (3000, 30, 2000, 5000), (3000, 30, 3000, 5000)]
    all_results = {}
    row, col = 1,1
    for seed in seeds:
        for m, r, n, N in size:
            print(f"---------- Start seed = {seed}, m = {m}, r = {r}, n = {n} ----------")
            results, name_instance, name, parameters = NMF.run_nmf(m, r, n, seed, N)
            name = "nmf"    # Rename the problem's name to have shorter name
            prepare_report((m, r, n), row, col, seed, seeds, results, name_instance, name, parameters, name_workbook, all_results)
            col += 8
        col = 1
        row += len(results) + 4
    print("\n ================= Successfully run all experiments ! =================")



def main():
    experiment_nmf()
    



if __name__ == "__main__":
    main()
