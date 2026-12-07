# Defines the Experiment as a class
# March 2021: First version: Ladan Shahshahani  - Maedbh King - Suzanne Witt,
# Revised 2023: Bassel Arafat, Jorn Diedrichsen, Ince Husain

import json
import os
import pandas as pd
import sys
import numpy as np
from datetime import datetime
import psychopy
from psychopy import visual, gui, event, core, logging
import MultiTaskBattery
import MultiTaskBattery.utils as ut
import MultiTaskBattery.gamepad as gamepad
import MultiTaskBattery.task_blocks as tasks
from MultiTaskBattery.ttl_clock import TTLClock
from MultiTaskBattery.screen import Screen
# import pylink as pl # to connect to eyelink


class Experiment:
    def __init__(self, const, subj_id, screen=None):
        """    A general class with attributes common to experiments

               Args:
                    const (module):
                        local constants.py module (see example_experiment/constants.py) as example
                    subj_id (str):
                        id for the subject
                    screen (Screen, optional):
                        an existing Screen to reuse; if None, a new one is opened
                Returns:
                    self (object):
                        an instance of the Experiment class
        """

        self.exp_name   = const.exp_name
        self.subj_id    = subj_id
        self.run_number = 0
        self.const = const
        self.ttl_clock = TTLClock()
        self.ttl_clock.ttl_button = getattr(const, 'ttl_key', 't')  # key the scanner trigger sends; differs by site
        # open screen and display fixation cross
        ### set the resolution of the subject screen here:
        self.screen = screen if screen is not None else Screen(const.screen)

        # game controller: set gamepad_buttons in constants.py to answer with a pad (see gamepad.py)
        gamepad.setup(const)

        # quit key: works at any point of the experiment (checked on every flip / key read); set quit_key = None in constants.py to disable
        quit_key = getattr(const, 'quit_key', 'escape')
        if quit_key:
            try:
                event.globalKeys.remove(quit_key)  # set by an earlier Experiment in this session
            except KeyError:
                pass
            event.globalKeys.add(key=quit_key, func=self.quit, name='quit')

        # eye tracking is optional: set eye_tracker = True in constants.py to enable (default False)
        self.eye_tracker = getattr(const, 'eye_tracker', False)

        # connect to the eyetracker already
        if self.eye_tracker:
            import pylink as pl
            self.pl = pl  # keep a handle so run() can call pylink (optional import, only when eye_tracker=True)
            # create an Eyelink class
            ## the default ip address is 100.1.1.1.
            ## in the ethernet settings of the laptop,
            ## set the ip address of the EyeLink ethernet connection
            ## to 100.1.1.2 and the subnet mask to 255.255.255.0
            self.tk = pl.EyeLink('100.1.1.1')

    def quit(self):
        """Closes the window and quits the experiment (bound to const.quit_key).
        Exits with code 3, so a script that started the run can tell it was stopped.
        The window closes as the program exits (closing it here, inside PsychoPy's key
        check, makes PsychoPy fail while it goes through its open windows).
        os._exit, not sys.exit: on Windows the key arrives in a callback of the window,
        which swallows a SystemExit, so sys.exit there does not stop the run."""
        if getattr(self, 'manifest', None):
            self.write_manifest('stopped')
            self.write_events()   # the blocks finished before Esc
        logging.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)

    def write_events(self):
        """Writes a BIDS events file for this scan into <subj>/events/, named by scan_num
        (sub-<subj>_task-<exp_name>_run-<scan_num>_events.tsv), so it can be copied into a BIDS
        folder as it is. One row for each instruction period ('instruction') and one for each
        task period (trial_type = task name, plus the condition when the block has one).
        Onsets are seconds since the first scanner trigger. Only for runs that waited for the
        trigger; turn on with write_events = True in constants.py (off by default)."""
        if not getattr(self.const, 'write_events', False) or getattr(self, 'scan_num', None) is None:
            return
        if not self.run_data_file.exists():
            return
        blocks = pd.read_csv(self.run_data_file, sep='\t')
        blocks = blocks[(blocks.run_num == self.run_number) & (blocks.attempt == self.attempt)]
        rows = []
        for task, (_, b) in zip(self.task_obj_list, blocks.iterrows()):
            if b.real_task_start_time > b.real_block_start_time:
                rows.append([b.real_block_start_time, b.real_task_start_time - b.real_block_start_time, 'instruction'])
            trial_type = b.task_name
            conds = task.trial_info['condition'].unique() if 'condition' in task.trial_info else []
            if len(conds) == 1:
                trial_type += f'_{conds[0]}'
            rows.append([b.real_task_start_time, b.real_task_end_time - b.real_task_start_time, trial_type])
        events = pd.DataFrame(rows, columns=['onset', 'duration', 'trial_type']).round(3)
        sub = ''.join(c for c in str(self.subj_id).removeprefix('sub-') if c.isalnum())
        task_label = ''.join(c for c in str(self.exp_name) if c.isalnum())
        events_dir = self.const.data_dir / self.subj_id / 'events'
        events_dir.mkdir(exist_ok=True)
        events.to_csv(events_dir / f'sub-{sub}_task-{task_label}_run-{self.scan_num:02d}_events.tsv',
                      sep='\t', index=False)

    def write_manifest(self, status):
        """Writes <subj_id>_run-<NN>_attempt-<k>_manifest.json next to the subject's data: what
        the run ran under (versions, the simple settings of constants.py, the display that opened)
        and its status: 'running' at the start, then 'finished' or 'stopped' (a crash leaves
        'running'). The attempt k counts the tries at this run: 1, then 2 for a rerun, and so on;
        it is also saved on every data row, so the tries stay apart. The first call of a run
        writes the file; later calls update it."""
        subj_dir = self.const.data_dir / self.subj_id
        name = f"{self.subj_id}_run-{self.run_number:02d}_attempt-"
        if not getattr(self, 'manifest', None):
            self.attempt = len(list(subj_dir.glob(name + '*_manifest.json'))) + 1
            settings = {}
            for key in dir(self.const):
                value = getattr(self.const, key)
                if key.startswith('_'):
                    continue
                try:
                    json.dumps(value)    # keep only values a json file can hold (no folders, modules)
                    settings[key] = value
                except TypeError:
                    pass
            window = self.screen.window
            self.manifest = {
                'subject': self.subj_id,
                'run_number': self.run_number,
                'attempt': self.attempt,
                'scan_num': None,
                'run_file': str(self.const.run_dir / self.run_filename),
                'wait_ttl': self.wait_ttl,
                'status': status,
                'start_time': datetime.now().isoformat(timespec='seconds'),
                'end_time': None,
                'versions': {'MultiTaskBattery': MultiTaskBattery.__version__,
                             'psychopy': psychopy.__version__,
                             'python': sys.version.split()[0]},
                'display': {'window_size': [int(s) for s in window.size],
                            'refresh_rate_hz': round(1 / window.monitorFramePeriod, 2)},
                'settings': settings,
            }
        else:
            self.manifest['status'] = status
            if status != 'running':
                self.manifest['end_time'] = datetime.now().isoformat(timespec='seconds')
        manifest_file = subj_dir / f"{name}{self.attempt}_manifest.json"
        with open(manifest_file, 'w') as f:
            json.dump(self.manifest, f, indent=2)

    def count_scan(self):
        """Called once the first scanner trigger has arrived: scan_num is 1 + the number of this
        subject's earlier runs that got a trigger, so it matches the scanner's own count of scans
        (run 5 repeated after run 8 is scan 9). Without a trigger (wait_ttl False) it stays None."""
        subj_dir = self.const.data_dir / self.subj_id
        earlier = [json.load(open(f)).get('scan_num') for f in subj_dir.glob(f"{self.subj_id}_run-*_manifest.json")]
        self.scan_num = sum(s is not None for s in earlier) + 1
        self.manifest['scan_num'] = self.scan_num
        self.write_manifest('running')

    def confirm_run_info(self):
        """
        Presents a GUI to confirm the settings for the run:

        The following parameters will be set:
        run_number      - run number
        subj_id         - id assigned to the subject
        ttl_flag        - should the program wait for the ttl pulse or not? For scanning THIS FLAG HAS TO BE SET TO TRUE

        Args:
        """
        # Step 1: Create a temporary small window for user feedback
        self.screen.start_screen(height=getattr(self.const, 'instruction_text_height', None),
                                 wrap_width=getattr(self.const, 'instruction_wrap_width', None))

        # a dialog box pops up so you can enter info
        #Set up input box
        inputDlg = gui.Dlg(title = f"{self.exp_name}")
        inputDlg.addField('Enter Subject id (str):',initial = self.subj_id)      # run number (int)
        inputDlg.addField('Enter Run Number (int):',initial = self.run_number+1)      # run number (int)
        inputDlg.addField('Wait for TTL pulse?', initial = True) # a checkbox for ttl pulse (set it true for scanning)

        inputDlg.show()

        if inputDlg.OK:
            self.subj_id        = str(inputDlg.data[0])
            self.run_number     = int(inputDlg.data[1])
            # the run file always follows the run number (run 3 -> run_03.tsv); a repeated
            # run is kept apart by its attempt number
            self.run_filename   = self.const.default_run_filename.format(f'{self.run_number:02d}')
            self.wait_ttl       = bool(inputDlg.data[2])
        else:
            sys.exit()

    def init_run(self):
        """initializing the run:
            making sure a directory is created for the behavioral results
            getting run file
            Initializes all the tasks for a run
        """

        # 1. get the run file info: creates self.run_info
        self.run_info = pd.read_csv(self.const.run_dir / self.run_filename,sep='\t')

        # 2. Initialize the all tasks that we need
        self.task_obj_list = [] # a list containing task objects in the run
        task_table = ut.get_task_table(self.const.exp_dir, getattr(self.const, 'task_modules', None)) # Get the task table for the experiment: next to the task modules, the experiment's own table (if it exists), then the general task table
        for t_num, task_info in self.run_info.iterrows():
            # create a task object for the current task, reads the trial file, and append it to the list
            t = task_table[task_table['name']== task_info.task_name]
            task_info['code'] = t.code
            task_info['descriptive_name'] = t.descriptive_name.iloc[0].capitalize()
            class_name = t.task_class.iloc[0]
            # Get the task class from the task modules
            TaskClass = ut.get_task_class(self.const,class_name)
            Task_obj  = TaskClass(task_info,
                                 screen = self.screen,
                                 ttl_clock = self.ttl_clock,
                                 const = self.const,
                                 subj_id = self.subj_id)
            Task_obj.init_task()
            self.task_obj_list.append(Task_obj)

        # 3. make subject folder in data/raw/<subj_id>
        subj_dir = self.const.data_dir / self.subj_id
        ut.dircheck(subj_dir) # making sure the directory is created!
        self.run_data_file = self.const.data_dir / self.subj_id / f"{self.subj_id}.tsv"

    def run(self):
        """
        run a run of the experiment
        """
        print(f"Running the experiment - run {self.run_number}")
        self.write_manifest('running')
        for task in self.task_obj_list:
            task.attempt = self.attempt     # saved on every trial row
        self.screen.fixation_cross()
        self.ttl_clock.reset()
        self.ttl_clock.wait_for_first_ttl(wait = self.wait_ttl)
        self.scan_num = None
        if self.wait_ttl:
            self.count_scan()
        for task in self.task_obj_list:
            task.scan_num = self.scan_num   # saved on every trial row
        run_data = []
        run_end_timestamp = None

        # Start the eyetracker
        if self.eye_tracker:
            self.start_eyetracker()

        for t_num, task in enumerate(self.task_obj_list):
            # clear keys in buffer
            event.clearEvents()

            # padded, to overwrite the TR counter line (printed with end='\r')
            print(f"Starting block {t_num+1}: {task.name}".ljust(60))

            # Take the task data from the run_info dataframe
            r_data = self.run_info.iloc[t_num].copy()

            # wait till it's time to start the task
            r_data['real_block_start_time'],r_data['start_ttl'],r_data['start_ttl_time'] = self.ttl_clock.wait_until(r_data.start_time)

            ## sending a message to the edf file specifying task name
            if self.eye_tracker:
                self.pl.sendMessageToFile(f"task_name: {task.name} start_track: {self.pl.currentUsec()} real start time {r_data.real_block_start_time} TR count {self.ttl_clock.ttl_count}")

            # display the instruction text for the task. (instructions are task specific)
            if r_data.instruction_dur > 0:
                task.display_instructions()

                # wait for a time period equal to instruction duration
                self.ttl_clock.wait_until(r_data.start_time + r_data.instruction_dur)

            # Run the task (which saves its data to the target)
            task.start_time = self.ttl_clock.get_time()
            r_data['real_task_start_time'] = task.start_time   # after the instructions; real_block_start_time is before them
            r_data['acc'],r_data['rt'] = task.run()

            # Add the end time of the task
            r_data['real_task_end_time'] = self.ttl_clock.get_time()
            if getattr(self.const, 'record_task_end_timestamp', False):
                r_data['task_end_timestamp'] = datetime.now().isoformat()
            # Run-level stamp: a single wall-clock time taken after the last task.
            # Also written onto the last row so it survives the save_per_task path.
            if getattr(self.const, 'record_run_end_timestamp', False) and t_num == len(self.task_obj_list) - 1:
                run_end_timestamp = datetime.now().isoformat()
                r_data['run_end_timestamp'] = run_end_timestamp
            run_data.append(r_data)

            # Optional: persist this task's data immediately so completed tasks survive a mid-run crash
            if getattr(self.const, 'save_per_task', True):
                task.save_data(self.subj_id, self.run_number)
                one_row = pd.DataFrame([r_data])
                one_row.insert(0, 'run_num', self.run_number)
                one_row.insert(1, 'attempt', self.attempt)
                one_row.insert(2, 'scan_num', self.scan_num)
                ut.append_data_to_file(self.run_data_file, one_row)

            # A fixation cross fills the gap before the next block. If the next block is due within
            # 0.1 s, it is skipped: it would only flash between this block's last screen and the next
            is_last = t_num == len(self.task_obj_list) - 1
            if is_last or self.ttl_clock.get_time() < self.run_info.start_time.iloc[t_num + 1] - 0.1:
                self.screen.fixation_cross()

            # If last task, wait until the endtime for the last task, which for imaging could be longer than the task duration
            # Note that endtime is not used for any task but the last one
            if t_num == len(self.task_obj_list)-1:
                self.ttl_clock.wait_until(self.ttl_clock.get_time() + 1.5)
                self.screen.fixation_cross()
                self.ttl_clock.wait_until(r_data.end_time)

        # Stop the eyetracker
        if self.eye_tracker:
            self.stop_eyetracker()
            self.tk.receiveDataFile(self.tk_filename, self.tk_filename)

        run_data = pd.DataFrame(run_data)
        if not getattr(self.const, 'save_per_task', True):
            # save the run data to the run file
            run_data.insert(0,'run_num',[self.run_number]*len(run_data))
            run_data.insert(1, 'attempt', self.attempt)
            run_data.insert(2, 'scan_num', self.scan_num)
            if getattr(self.const, 'record_run_end_timestamp', False) and run_end_timestamp is not None:
                run_data['run_end_timestamp'] = run_end_timestamp
            ut.append_data_to_file(self.run_data_file, run_data )

            for task in self.task_obj_list:
                task.save_data(self.subj_id, self.run_number)
        self.write_manifest('finished')
        self.write_events()
        self.manifest = None   # Esc from here on (score board, dialog) leaves this run 'finished'

        # show the scoreboard (set show_scoreboard = False in constants.py to skip it)
        if getattr(self.const, 'show_scoreboard', True):
            self.display_run_feedback(run_data)


    def display_run_feedback(self, run_data):
        """ Displays a score board for the tasks in the task_list

            Args:
                run_data (pd.DataFrame): a dataframe containing the run data
        """
        # Optional: Summarize the behavioural data from different conditions of the same task
        ignore_conditions = True
        if ignore_conditions:
            # Ignore Nans
            run_data = run_data.groupby('task_name', as_index=False).agg({'acc': lambda x: x.mean(skipna=True), 'rt': lambda x: x.mean(skipna=True)})

        # Define column headers
        scores = [["Score:", "", ""], ["", "Correct", "Time"]]
        # Add each task's data to the score text
        task_object_names = [obj.name for obj in self.task_obj_list]
        for r, name in enumerate(run_data.task_name.values):
            task_idx = task_object_names.index(name)
            if self.task_obj_list[task_idx].feedback_type.lower() != 'none':
                task_name = f"{self.task_obj_list[task_idx].descriptive_name}"
                acc = run_data.acc[r]
                accuracy = f"{int(acc*100)} %" if not np.isnan(acc) else "-"
                rt = f"{run_data.rt[r]:.2f} s" if not np.isnan(run_data.rt[r]) else "-"
                scores.append([task_name, accuracy, rt])

        # Display settings
        # Height of the text elements: allow experiment-specific override via
        # const.scoreboard_text_height; fall back to original default (1.3 deg).
        height = getattr(self.const, 'scoreboard_text_height', None) or 1.3
        gap = [8 * height / 1.3, 1.6 * height / 1.3] # Gap between entries [between_columns, between_rows]; scales with height so the whole board shrinks together
        cols=len(scores[0])
        rws=len(scores)

        # flatten scores
        scores_flat = [item for sublist in scores for item in sublist]

        # Generate position points
        points = np.array([[(1 + i - (cols + 1) / 2) * gap[0], (1 + j - (rws + 1) / 2) * gap[1]]
                        for j in range(rws) for i in range(cols)])
        # Reverse the order of the rows (to run from top to bottom)
        points = points.reshape(rws, cols, 2)[::-1].reshape(-1, 2)

        # Make the score display elements
        elements = []
        for Idx in range(len(scores_flat)):
            # The task names are the first column. Anchor them on the right so that a
            # long name grows away from the scores instead of running into them.
            name_column = Idx % cols == 0
            element = visual.TextStim(win=self.screen.window,
                        text = str(scores_flat[Idx]), # Variable text
                        font = 'Ubuntu Mono',
                        pos = points[Idx],
                        height = height,
                        wrapWidth = 100,
                        color=[-1, -1, -1],
                        ori = 0,
                        anchorHoriz = 'right' if name_column else 'center',
                        alignText = 'right' if name_column else 'center',
                        units='deg')
            elements.append(element)
        # Draw the scores
        [el.draw() for el in elements]
        self.screen.window.flip()

        # Wait for a key press to continue.
        # By default, *any* key will dismiss the scoreboard.
        # If `continue_key` is defined in `constants.py`,
        # only that key will be accepted (useful for tasks where participants press keys accidentally).
        continue_key = getattr(self.const, "continue_key", None)
        if continue_key:
            event.waitKeys(keyList=[continue_key])
        else:
            event.waitKeys()


    def start_eyetracker(self):
        """
        sets up a connection with the eyetracker and start recording eye position
        """

        # opening an edf file to store eye recordings
        ## the file name should not have too many characters (<=8?)
        ### get the run number
        self.tk_filename = f"s_{self.run_number}.edf"
        # self.tk_filename = f"{self.subj_id}_r{self.run_number}.edf"
        self.tk.openDataFile(self.tk_filename)
        # set the sampling rate for the eyetracker
        ## you can set it to 500 or 250
        self.tk.sendCommand("sample_rate  500")
        # start eyetracking and send a text message to tag the start of the file
        self.tk.startRecording(1, 1, 1, 1)
        # pl.sendMessageToFile(f"task_name: {self.task_name} start_track: {pl.currentUsec()}")
        return

    def stop_eyetracker(self):
        """
        Stop recording and close the EDF file.

        - Receiving the EDF file takes time and might be problematic during scanning.
        - It may be better to copy the EDF files from the EyeLink host computer afterwards.
        """
        self.tk.stopRecording()
        self.tk.closeDataFile()
        # self.tk.receiveDataFile(self.tk_filename, self.tk_filename)
        self.tk.close()
        return
