# Created 2023: Bassel Arafat, Jorn Diedrichsen, Ince Hussain
import os
from pathlib import Path
import pandas as pd
import MultiTaskBattery.task_blocks as tasks
import MultiTaskBattery.task_file as task_files
from MultiTaskBattery.fetch import CACHE_DIR

# DEPRECATED: kept for backwards compatibility with external user scripts.
# make_files.py no longer consults this list — instead it inspects each task's
# make_task_file signature for a run_number parameter. To opt your task out of
# receiving a run_number, simply omit it from the signature.
tasks_without_run_number = ['n_back', 'verb_generation', 'rest', 'tongue_movement',
                            'oddball', 'demand_grid', 'demand_grid_easy_diff','finger_sequence', 'finger_sequence_surprise', 'flexion_extension',
                            'visual_search', 'serial_reaction_time', 'rest_surprise', 'rest_surprise_images', 'rest_surprise_sound_images','temp_deviant']

def dircheck(path2dir):
    """
    Checks if a directory exists! if it does not exist, it creates it
    Args:
        dir_path (str, path)
            path to the directory you want to be created
    """
    if not os.path.exists(path2dir):
        print(f"creating {path2dir}")
        os.makedirs(path2dir)

def append_data_to_file(filename,data):
    """ Appends a data frame to an (possibly) existing tsv file
    Args:
        filename (str):
            path to the file
        data (dataframe):
            data to be appended to the file
    """
    if os.path.isfile(filename):
        old_data = pd.read_csv(filename, sep = '\t')
        # Every column of either part, in order, so none is lost below
        columns = list(dict.fromkeys(list(old_data.columns) + list(data.columns)))
        # Leave out columns that are empty in one part (e.g. acc of a rest block) while
        # joining: pandas warns about them, and reindex adds them back as empty cells
        old_data = old_data.dropna(axis=1, how='all')
        data = data.dropna(axis=1, how='all')
        data = pd.concat([old_data, data], axis=0).reindex(columns=columns)
    data.to_csv(filename, sep = '\t', index = False)

def module_dirs(task_modules):
    """Folders holding the task modules: a task library keeps its
    task_table.tsv and stimuli/ next to its code."""
    return [Path(m.__file__).resolve().parent for m in (task_modules or [])]

def get_task_table(exp_dir=None, task_modules=None):
    """ Reads the task_table.tsv files and concatenates them, avoiding duplicates.
    Tables are read in order: next to each task module, then the experiment's,
    then the package's; for a name in more than one table, the first one wins.
    Args:
        exp_dir (str, path, optional):
            path to the experiment directory. If None, its table is not read.
        task_modules (list, optional):
            task modules (const.task_modules); a task_table.tsv next to a
            module is read, e.g. from a task library outside the experiment.
    Returns:
        task_table (dataframe):
            dataframe containing the task table
    """
    tables = [d / 'task_table.tsv' for d in module_dirs(task_modules)]
    if exp_dir is not None:
        tables.append(Path(exp_dir) / 'task_table.tsv')
    tables.append(Path(__file__).parent / 'task_table.tsv')  # package table last, as fallback
    task_table = pd.concat([pd.read_csv(t, sep='\t') for t in tables if os.path.isfile(t)], axis=0)
    return task_table.drop_duplicates(subset='name').reset_index(drop=True)

def get_task_class(const, class_name):
    """ Searches for the task class in the list of task modules and returns it
    Args:
        const (constant object):
            constant.py object containing the list of task modules to search for the task class
        class_name (str):
            name of the task class to be searched for   
    Returns:        
        TaskClass (class):
            the task class that was searched for
    """
    # First tries to find the class in the custom list of task modules
    if hasattr(const, 'task_modules'):
        for module in const.task_modules:
            if hasattr(module, class_name):
                return getattr(module, class_name)
    if hasattr(tasks, class_name):
        return getattr(tasks, class_name)
    else:
        raise NameError(f"Task class {class_name} not found in any of the task modules, make sure to add the module to the list of task_modules in constants.py")

def get_task_file_class(const, class_name):
    """ Searches for the TaskFile class in the list of task modules and returns it.
    Mirrors get_task_class but for the file-generation side. Custom TaskFile
    classes follow a '<class>File' naming convention so they can coexist with
    their matching Task class in the same module (e.g. SilentWord and
    SilentWordFile in my_tasks.py).

    Args:
        const (constant object):
            constants.py object containing the task_modules list
        class_name (str):
            base class name from task_table.tsv (e.g. 'SilentWord')
    Returns:
        TaskFileClass (class):
            the TaskFile class that was searched for
    """
    # First tries '<class>File' in the custom list of task modules
    if hasattr(const, 'task_modules'):
        suffixed = class_name + 'File'
        for module in const.task_modules:
            if hasattr(module, suffixed):
                return getattr(module, suffixed)
    # Otherwise fall back to the framework's task_file module (bare class name)
    if hasattr(task_files, class_name):
        return getattr(task_files, class_name)
    else:
        raise NameError(f"TaskFile class {class_name} (or {class_name}File) not found in any task module, make sure to add the module to task_modules in constants.py")


# --- Stimulus resolution -------------------------------------------------
# Stimuli are resolved with the same local-first, package-fallback logic that
# task *classes* use (see get_task_class / get_task_file_class): each root is
# searched in order, and the package's own bundled stimuli are always appended
# as a final fallback. This lets a custom task keep its stimuli in the
# experiment folder while built-in tasks still resolve from the package.
# The package's stimuli live at <repo_root>/stimuli, i.e. one level up from this
# module's package directory. After those comes the stimulus cache that
# `mtb fetch` downloads into (see fetch.py).
_PACKAGE_STIM_DIR = Path(__file__).resolve().parents[1] / 'stimuli'


def stim_roots(const):
    """Return the ordered list of stimulus root directories to search.

    Searches the ``stimuli`` folder next to each module in ``const.task_modules``
    first, then ``const.stim_dirs`` (a list of roots) if it is defined, otherwise
    the single ``const.stim_dir``. The package's bundled ``stimuli`` folder is
    appended next, then the stimulus cache filled by ``mtb fetch``
    (deduplicated), so built-in tasks still resolve.

    Args:
        const: the experiment constants module/object.
    Returns:
        list[Path]: roots to search, in priority order (local first, package last).
    """
    roots = [d / 'stimuli' for d in module_dirs(getattr(const, 'task_modules', None))]
    roots += getattr(const, 'stim_dirs', None) or [getattr(const, 'stim_dir', _PACKAGE_STIM_DIR)]
    roots.append(_PACKAGE_STIM_DIR)
    roots.append(CACHE_DIR)
    return list(dict.fromkeys(Path(r).resolve() for r in roots))


def find_stim(const, task_name, *parts, must_exist=True):
    """Resolve a single stimulus file for a task across the stimulus roots.

    Searches ``<root>/<task_name>/<parts...>`` in each root (local first, package
    last) and returns the first path that exists. Because the local roots are
    searched first, appending the package fallback can never change a lookup that
    already succeeds - it can only rescue one that would otherwise fail.

    Args:
        const: the experiment constants module/object.
        task_name (str): task subfolder name (usually ``self.name``).
        *parts (str): path components under the task folder - a filename, or e.g.
            ``'clips', 'foo.mov'`` for a nested subfolder.
        must_exist (bool): if True (default) raise ``FileNotFoundError`` when the
            file is in none of the roots; if False, return the path under the
            first root (useful when writing a file rather than reading one).
    Returns:
        Path: the resolved stimulus path.
    """
    roots = stim_roots(const)
    for r in roots:
        p = r.joinpath(task_name, *parts)
        if p.exists():
            return p
    if must_exist:
        sub = str(Path(*parts)) if parts else ''
        raise FileNotFoundError(
            f"Stimulus '{task_name}/{sub}' not found in any stimulus root: "
            f"{[str(r) for r in roots]}. If it is a built-in task, run `mtb fetch {task_name}`.")
    return roots[0].joinpath(task_name, *parts)


def find_stim_dir(const, task_name):
    """Resolve a task's stimulus *directory* across the stimulus roots.

    Returns the first ``<root>/<task_name>`` that is an existing directory. Use
    this for the cases that operate on the folder itself (e.g. globbing for a set
    of files) rather than resolving one named file. If no root has the folder,
    the path under the first root is returned so callers get a sensible location
    for error messages.

    Args:
        const: the experiment constants module/object.
        task_name (str): task subfolder name (usually ``self.name``).
    Returns:
        Path: the resolved task stimulus directory.
    """
    for r in stim_roots(const):
        d = r / task_name
        if d.is_dir():
            return d
    return stim_roots(const)[0] / task_name
